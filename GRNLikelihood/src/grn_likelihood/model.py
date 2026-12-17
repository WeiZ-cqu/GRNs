"""Multiscale convolutional GRN with state-conditioned categorical routing.

State-conditioned categorical posteriors use direct probability
straight-through gradients.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


def conv(cin, cout, k=1, zero=False):
    c = nn.Conv2d(cin, cout, k, padding=k // 2)
    nn.init.zeros_(c.bias)
    if zero:
        nn.init.zeros_(c.weight)
    return c


class Block(nn.Module):
    """VDVAE bottleneck block: 1x1 -> kxk -> kxk -> 1x1 with GELU pre-activations (no activation normalization)."""

    def __init__(
        self,
        cin,
        cmid,
        cout,
        k=3,
        residual=True,
        zero_last=False,
        down=1,
        fp32_last=False,
        norm=False,
        ucap=0.0,
    ):
        super().__init__()
        self.residual, self.down, self.fp32_last, self.ucap = residual, down, fp32_last, ucap
        self.norm = nn.Identity()
        self.c1, self.c2, self.c3 = conv(cin, cmid), conv(cmid, cmid, k), conv(cmid, cmid, k)
        self.c4 = conv(cmid, cout, zero=zero_last)
        self.ckpt = False  # recompute this (deterministic) block in the backward pass instead of storing its activations

    def forward(self, x):
        if self.ckpt and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)

    def _forward(self, x):
        h = F.gelu(self.c3(F.gelu(self.c2(F.gelu(self.c1(F.gelu(self.norm(x))))))))
        if self.fp32_last:
            with torch.autocast(x.device.type, enabled=False):
                h = self.c4(h.float())
        else:
            h = self.c4(h)
        out = x + softcap(h, self.ucap) if self.residual else h
        return F.avg_pool2d(out, self.down) if self.down > 1 else out


def softcap(h, s):
    """Bound the residual update by s*tanh(h/s)."""
    return s * torch.tanh(h / s) if s else h


def parse(s):
    """VDVAE layer strings: '64x3' = 3 layers at res 64; '64d2' = layer then downsample /2; '8m4' = new res 8 mixing in res 4."""
    out = []
    for ss in s.split(","):
        if "x" in ss:
            r, n = map(int, ss.split("x"))
            out += [(r, None)] * n
        elif "m" in ss or "d" in ss:
            out.append(tuple(map(int, ss.replace("m", "d").split("d"))))
        else:
            out.append((int(ss), None))
    return out


def width_fn(H):
    """Channel width per resolution: H.widths like '64:256,128:128,256:64' overrides H.width at those resolutions."""
    w = (
        {int(k): int(v) for k, v in (t.split(":") for t in H.widths.split(","))}
        if getattr(H, "widths", "")
        else {}
    )

    def wr(r):
        return w.get(r, H.width)

    return wr, lambda r: max(int(wr(r) * H.bottleneck), getattr(H, "min_mid", 0))


def lik(H):
    return getattr(H, "lik", "dmol")


def data_to_x(H, u8):
    """uint8 images (B, C, H, W) -> model input in [-1, 1]. 'bern': each pixel ~ Bernoulli(intensity) (dynamic binarization;
    an image that is already binary (0 / 255) is unchanged)."""
    if lik(H) == "bern":
        x01 = u8.float() / 255
        return (torch.rand_like(x01) < x01).float() * 2 - 1
    if H.bits == 8:
        return u8.float() / 127.5 - 1
    return (
        torch.div(u8, 2 ** (8 - H.bits), rounding_mode="floor").float() / (2**H.bits - 1)
    ) * 2 - 1


def n_dims(H):
    """Modelled dimensions per image (a zero-padding border of H.crop pixels is not part of the likelihood)."""
    return getattr(H, "channels", 3) * (H.res - 2 * getattr(H, "crop", 0)) ** 2


def log_probs(logits, unimix):
    """Log-probabilities over the K modules (dim 2 of a (B, G, K, r, r) tensor)."""
    if (
        unimix > 0
    ):  # q = (1-u) softmax + u/K : a floor on the categorical, still an exact distribution
        return torch.log((1 - unimix) * logits.softmax(2) + unimix / logits.shape[2])
    return F.log_softmax(logits, 2)


def route(lq, H):
    """Draw a categorical sample; use posterior probabilities for the ST gradient.

    Gumbel-max is only a categorical sampling implementation. There is no
    Gumbel-Softmax relaxation, temperature, or perturbed soft backward weight.
    """
    g = -torch.log(-torch.log(torch.rand_like(lq).clamp(1e-10, 1 - 1e-7)))
    idx = (lq + g).argmax(2, keepdim=True)
    hard = torch.zeros_like(lq).scatter_(2, idx, 1.0)
    q = lq.exp()
    return idx, hard + q - q.detach()


class RouteLayer(nn.Module):
    """Embedding-conditioned transformations with explicit prior/posterior routers."""

    def __init__(self, H, res, mixin, n):
        super().__init__()
        wr, cmr = width_fn(H)
        w, cm, k = wr(res), cmr(res), 3 if res > 2 else 1
        self.G = 1
        self.res, self.mixin, self.K, self.C, self.H = res, mixin, H.K, H.K, H
        self.ucap = H.ucap
        self.prior = Block(w, cm, H.K + w, k, residual=False, zero_last=True, fp32_last=True)
        self.post = Block(2 * w, cm, H.K, k, residual=False, fp32_last=True)
        self.codes = nn.Conv2d(H.K, w, 1, bias=False)
        nn.init.normal_(self.codes.weight, std=H.code_std * math.sqrt(1 / n))
        self.R = Block(w, cm, w, k, ucap=self.ucap)
        self.R.c4.weight.data *= math.sqrt(1 / n)

    def forward(self, z, acts, mode, t=1.0):
        pf = self.prior(z)
        p_logits, zh = pf[:, : self.C].float(), z + softcap(pf[:, self.C :], self.ucap)
        B, r = z.shape[0], z.shape[-1]
        p_logits = p_logits.reshape(B, 1, self.K, r, r)
        if mode == "sample":
            lp = log_probs(p_logits / t, self.H.unimix)
            g = -torch.log(-torch.log(torch.rand_like(lp).clamp(1e-10, 1 - 1e-7)))
            w = torch.zeros_like(lp).scatter_(2, (lp + g).argmax(2, keepdim=True), 1.0)
            stats = None
        else:
            q_logits = self.post(torch.cat([z, acts], 1)).float().reshape(B, 1, self.K, r, r)
            lq, lp = log_probs(q_logits, self.H.unimix), log_probs(p_logits, self.H.unimix)
            q = lq.exp()
            kl = (q * (lq - lp)).sum((1, 2))
            idx, w = route(lq, self.H)
            stats = dict(
                kl=kl, q=q, lq=lq.gather(2, idx).sum((1, 2)), lp=lp.gather(2, idx).sum((1, 2))
            )
            if mode == "eval":
                stats.update(qmax=q_logits.abs().amax(), pmax=p_logits.abs().amax())
        z = self.R(zh + self.codes(w.reshape(B, self.C, r, r).to(zh.dtype)))
        if mode == "eval":
            stats["zrms"] = z.float().pow(2).mean().sqrt()
        return z, stats


class Encoder(nn.Module):
    def __init__(self, H):
        super().__init__()
        wr, cmr = width_fn(H)
        layers = parse(H.enc)
        self.inp = conv(getattr(H, "channels", 3), wr(H.res), 3)
        self.blocks = nn.ModuleList(
            [
                Block(
                    wr(r),
                    cmr(r),
                    wr(r),
                    3 if r > 2 else 1,
                    down=d or 1,
                    norm=bool(getattr(H, "norm", 0)),
                    ucap=getattr(H, "ucap", 0.0),
                )
                for r, d in layers
            ]
        )
        # width change when downsampling to a resolution with a different width
        self.proj = nn.ModuleList(
            [
                conv(wr(r), wr(r // d)) if d and wr(r // d) != wr(r) else nn.Identity()
                for r, d in layers
            ]
        )
        for b in self.blocks:
            b.c4.weight.data *= math.sqrt(1 / len(layers))

    def forward(self, x):
        x = self.inp(x)
        acts = {x.shape[-1]: x}
        for b, pj in zip(self.blocks, self.proj):
            x = pj(b(x))
            acts[x.shape[-1]] = x
        return acts


class Decoder(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.H = H
        wr, _ = width_fn(H)
        layers = parse(H.dec)
        self.layers = nn.ModuleList([RouteLayer(H, r, m, len(layers)) for r, m in layers])
        self.z0 = nn.ParameterDict(
            {
                str(r): nn.Parameter(torch.zeros(1, wr(r), r, r))
                for r in sorted({r for r, _ in layers})
            }
        )
        # width change when mixing a lower-resolution state into a resolution with a different width
        self.proj = nn.ModuleDict(
            {str(r): conv(wr(m), wr(r)) for r, m in layers if m is not None and wr(m) != wr(r)}
        )
        self.gain = nn.Parameter(torch.ones(1, wr(H.res), 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, wr(H.res), 1, 1))
        self.out_norm = nn.Identity()
        self.out = conv(wr(H.res), H.n_mix * 10 if lik(H) == "dmol" else getattr(H, "channels", 3))

    def forward(self, acts, n, mode, t=1.0, cut=None):
        """cut: if given, layers [0, cut) route with the posterior and layers [cut, L) sample from the prior."""
        xs, stats = {}, []
        for i, L in enumerate(self.layers):
            z = xs[L.res] if L.res in xs else self.z0[str(L.res)].expand(n, -1, -1, -1)
            if L.mixin is not None:
                zm = self.proj[str(L.res)](xs[L.mixin]) if str(L.res) in self.proj else xs[L.mixin]
                z = z + F.interpolate(zm, scale_factor=L.res // L.mixin)
            mi = mode if cut is None else ("eval" if i < cut else "sample")
            z, s = L(
                z,
                None if acts is None else acts[L.res],
                mi,
                t[i] if isinstance(t, (list, tuple)) else t,
            )
            xs[L.res] = z
            stats.append(s)
        with torch.autocast(xs[self.H.res].device.type, enabled=False):
            return self.out(self.out_norm(xs[self.H.res].float()) * self.gain + self.bias), stats


def dmol_logp(x, emission, bits=8):
    """log p(x) in nats per image under the PixelCNN++ discretized logistic mixture. x in [-1,1] (B,3,H,W), l (B,10M,H,W)."""
    B, _, Hh, W = x.shape
    M = emission.shape[1] // 10
    logit_pi = emission[:, :M]
    emission = emission[:, M:].reshape(B, 3, 3 * M, Hh, W)
    mu, log_s, coef = (
        emission[:, :, :M],
        emission[:, :, M : 2 * M].clamp(min=-7.0),
        torch.tanh(emission[:, :, 2 * M :]),
    )
    xc = x.unsqueeze(2)
    mu = torch.stack(
        [
            mu[:, 0],
            mu[:, 1] + coef[:, 0] * xc[:, 0],
            mu[:, 2] + coef[:, 1] * xc[:, 0] + coef[:, 2] * xc[:, 1],
        ],
        1,
    )
    c = xc - mu
    inv_s = torch.exp(-log_s)
    half = 1.0 / (2**bits - 1)
    plus, minus = inv_s * (c + half), inv_s * (c - half)
    cdf_delta = torch.sigmoid(plus) - torch.sigmoid(minus)
    mid = inv_s * c
    lp = torch.where(
        xc < -0.999,
        plus - F.softplus(plus),
        torch.where(
            xc > 0.999,
            -F.softplus(minus),
            torch.where(
                cdf_delta > 1e-5,
                torch.log(cdf_delta.clamp(min=1e-12)),
                mid - log_s - 2.0 * F.softplus(mid) - math.log((2**bits - 1) / 2),
            ),
        ),
    )
    lp = lp.sum(1) + F.log_softmax(logit_pi, 1)
    return torch.logsumexp(lp, 1).sum((1, 2))


def bern_logp(x, emission, crop=0):
    """log p(x) in nats per image under independent Bernoullis with logits l (B,C,H,W); x in {-1, 1}. A border of `crop`
    pixels (zero padding, e.g. MNIST 28 -> 32) is not modelled."""
    lp = (x > 0).float() * emission - F.softplus(emission)
    if crop:
        lp = lp[..., crop:-crop, crop:-crop]
    return lp.sum((1, 2, 3))


def dmol_sample(emission, noise=True, bits=8):
    """Sample discrete RGB observations, or display a selected component's means."""
    if not 1 <= bits <= 8:
        raise ValueError("Observation precision must lie between 1 and 8 bits.")
    emission = emission.float()
    B, _, Hh, W = emission.shape
    M = emission.shape[1] // 10
    probabilities = emission[:, :M].permute(0, 2, 3, 1).reshape(-1, M).softmax(-1)
    k = torch.multinomial(probabilities, 1).reshape(B, 1, Hh, W)
    p = emission[:, M:].reshape(B, 3, 3 * M, Hh, W)

    def sel(a):
        return a.gather(2, k.unsqueeze(1).expand(-1, 3, -1, -1, -1))[:, :, 0]

    mu, log_s, coef = (
        sel(p[:, :, :M]),
        sel(p[:, :, M : 2 * M]).clamp(min=-7.0),
        torch.tanh(sel(p[:, :, 2 * M :])),
    )
    levels = 2**bits - 1

    def observe(mean, channel):
        if not noise:
            return mean.clamp(-1, 1)
        uniform = torch.rand_like(mean).clamp_min(torch.finfo(mean.dtype).tiny)
        value = mean + log_s[:, channel].exp() * (uniform.log() - torch.log1p(-uniform))
        index = ((value.clamp(-1, 1) + 1) * (levels / 2)).round()
        return index * (2.0 / levels) - 1

    # Later channels condition on the discrete observation, not a continuous draw.
    x0 = observe(mu[:, 0], 0)
    x1 = observe(mu[:, 1] + coef[:, 0] * x0, 1)
    x2 = observe(mu[:, 2] + coef[:, 1] * x0 + coef[:, 2] * x1, 2)
    return torch.stack([x0, x1, x2], 1)


class GRN(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.H = H
        self.enc, self.dec = Encoder(H), Decoder(H)
        if getattr(
            H, "ckpt_res", 0
        ):  # memory: activation recomputation for the blocks at resolution >= ckpt_res (not the routing)
            blocks = [(r, b) for (r, _), b in zip(parse(H.enc), self.enc.blocks)]
            blocks += [(L.res, b) for L in self.dec.layers for b in (L.prior, L.post, L.R)]
            for r, b in blocks:
                b.ckpt = r >= H.ckpt_res

    def forward(self, x):
        """Returns per-image -log p(x|tau) and sum_l KL (nats), plus per-layer stats. x in [-1,1]."""
        emission, stats = self.dec(self.enc(x), x.shape[0], "train")
        nll = -self.logp(x, emission)
        kl = torch.stack([s["kl"].sum((1, 2)) for s in stats], 1)  # (B, L)
        return nll, kl, stats

    def logp(self, x, emission):
        """log p(x | emission parameters l), nats per image."""
        if lik(self.H) == "bern":
            return bern_logp(x, emission.float(), getattr(self.H, "crop", 0))
        return dmol_logp(x, emission, self.H.bits)

    def emit(self, emission, noise):
        """Image in [-1, 1] from the emission parameters: DMoL sample / selected component mean, or Bernoulli sample /
        pixel probabilities."""
        if lik(self.H) == "bern":
            p = torch.sigmoid(emission.float())
            return ((torch.rand_like(p) < p).float() if noise else p) * 2 - 1
        return dmol_sample(emission, noise, self.H.bits)

    @torch.no_grad()
    def log_weights(self, x):
        """One importance sample per image: log p(x|tau) + log p(tau) - log q(tau|x), and the ELBO terms."""
        emission, stats = self.dec(self.enc(x), x.shape[0], "eval")
        logpx = self.logp(x, emission)
        lw = logpx + sum((s["lp"] - s["lq"]).sum((1, 2)) for s in stats)
        return lw, logpx, sum(s["kl"].sum((1, 2)) for s in stats)

    @torch.no_grad()
    def sample(self, n, t=1.0, noise=False):
        emission, _ = self.dec(None, n, "sample", t)
        return self.emit(emission, noise)

    @torch.no_grad()
    def partial(self, x, cut, t=1.0):
        """Posterior routes for the first `cut` layers, prior samples afterwards."""
        emission, _ = self.dec(self.enc(x), x.shape[0], "eval", t, cut=cut)
        return self.emit(emission, False)

    @torch.no_grad()
    def reconstruct(self, x, noise=False):
        emission, _ = self.dec(self.enc(x), x.shape[0], "eval")
        return self.emit(emission, noise)
