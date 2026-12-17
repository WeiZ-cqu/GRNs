"""Prepare MNIST and CelebA-HQ-256 from their raw image datasets."""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def mnist(raw, output):
    arrays = []
    checks = [
        ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
        ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    ]
    for name, digest in checks:
        path = raw / name
        if hashlib.md5(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Official MNIST checksum mismatch: {name}")
        content = gzip.decompress(path.read_bytes())
        magic, n, height, width = struct.unpack(">IIII", content[:16])
        if magic != 2051 or (height, width) != (28, 28):
            raise ValueError("Invalid MNIST IDX image header")
        image = np.frombuffer(content[16:], np.uint8).reshape(n, 28, 28)
        arrays.append(np.pad(image, ((0, 0), (2, 2), (2, 2)))[..., None])
    train, test = arrays
    if len(train) != 60000 or len(test) != 10000:
        raise ValueError("Unexpected MNIST split sizes")
    rng = np.random.RandomState(0)
    # Use a fixed RNG offset for deterministic evaluation binarization.
    rng.random_sample(train[55000:].shape)
    test = (rng.random_sample(test.shape) < test / 255.0).astype(np.uint8) * 255
    np.save(output / "train.npy", train)
    np.save(output / "test.npy", test)
    return {
        "train_images": 60000,
        "evaluation_images": 10000,
        "training_binarization": "dynamic",
        "test_binarization_seed": 0,
        "test_binarization": "fixed",
        "padding": 2,
    }


def records(path):
    with open(path, "rb") as stream:
        while header := stream.read(8):
            if len(header) != 8:
                raise ValueError("Truncated TFRecord header")
            (size,) = struct.unpack("<Q", header)
            if len(stream.read(4)) != 4:
                raise ValueError("Truncated TFRecord length checksum")
            payload = stream.read(size)
            if len(payload) != size or len(stream.read(4)) != 4:
                raise ValueError("Truncated TFRecord payload")
            yield payload


def varint(buffer, index):
    result = shift = 0
    while True:
        value = buffer[index]
        index += 1
        result |= (value & 0x7F) << shift
        shift += 7
        if value < 128:
            return result, index


def fields(buffer):
    index = 0
    while index < len(buffer):
        key, index = varint(buffer, index)
        wire = key & 7
        if wire == 0:
            value, index = varint(buffer, index)
        elif wire == 2:
            size, index = varint(buffer, index)
            value, index = buffer[index : index + size], index + size
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield key >> 3, wire, value


def example(buffer):
    result = {}
    for _, _, features in fields(buffer):
        for _, _, entry in fields(features):
            items = {k: v for k, _, v in fields(entry)}
            for kind, _, values in fields(items[2]):
                if kind == 1:
                    result[items[1].decode()] = next(fields(values))[2]
                elif kind == 3:
                    integers = []
                    for _, wire, value in fields(values):
                        if wire == 2:
                            index = 0
                            while index < len(value):
                                integer, index = varint(value, index)
                                integers.append(integer)
                        else:
                            integers.append(value)
                    result[items[1].decode()] = integers
    return result


def celebahq256(raw, output):
    for split, filename, count in [("train", "train.npy", 27000), ("validation", "test.npy", 3000)]:
        paths = sorted((raw / split).glob(f"{split}-r08-s-*-of-*.tfrecords"))
        if not paths:
            raise FileNotFoundError(f"No r08 TFRecords found in {raw / split}")
        temporary = output / (filename + ".partial")
        array = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.uint8, shape=(count, 256, 256, 3)
        )
        index = 0
        for path in paths:
            for payload in records(path):
                value = example(payload)
                image = np.frombuffer(value["data"], np.uint8).reshape(value["shape"])
                if image.shape == (3, 256, 256):
                    image = image.transpose(1, 2, 0)
                if image.shape != (256, 256, 3) or index >= count:
                    raise ValueError("Unexpected CelebA-HQ record shape or split size")
                array[index] = image
                index += 1
        if index != count:
            raise ValueError(f"Expected {count} {split} images; found {index}")
        array.flush()
        del array
        temporary.replace(output / filename)
    return {
        "train_images": 27000,
        "evaluation_images": 3000,
        "evaluation_source_split": "validation",
        "source": "Glow celeba-tfr r08",
        "stored_precision": "8-bit",
        "model_precision": "5-bit floor quantization",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["mnist", "celebahq256"], required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / n).exists() for n in ["train.npy", "test.npy", "manifest.json"]):
        raise FileExistsError("Use an empty destination; existing arrays are not overwritten")
    metadata = globals()[args.dataset](args.raw, args.output)
    metadata.update(dataset=args.dataset, layout="NHWC", dtype="uint8")
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
