#!/usr/bin/env python3
"""Export MNIST-format IDX samples as dependency-free grayscale PNG files.

The input files are the same official MNIST files consumed by both
torchvision.datasets.MNIST and this project's Ada MNIST dataset binding.
Only Python's standard library is used so the exporter also works inside the
project's Apptainer image.
"""

from __future__ import annotations

import argparse
import binascii
import struct
import zlib
from pathlib import Path


def read_u32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">I", data, offset)[0]


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(
        ">I", binascii.crc32(body) & 0xFFFFFFFF
    )


def write_grayscale_png(path: Path, pixels: bytes, width: int, height: int) -> None:
    rows = b"".join(
        b"\x00" + pixels[row * width : (row + 1) * width]
        for row in range(height)
    )
    png = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(
            b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
        )
        + png_chunk(b"IDAT", zlib.compress(rows, level=9))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export official MNIST test or training samples to PNG"
    )
    parser.add_argument("data_dir", nargs="?", default="data")
    parser.add_argument("output_dir", nargs="?", default="data/examples/mnist")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument(
        "--dataset-name",
        default="mnist",
        help="name used in output filenames, for example mnist or fashion",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()

    if args.start < 0 or args.count < 1:
        parser.error("--start must be nonnegative and --count must be positive")
    if not args.dataset_name or not all(
        character.isalnum() or character in "-_"
        for character in args.dataset_name
    ):
        parser.error("--dataset-name may contain only letters, digits, '-' and '_'")

    prefix = "t10k" if args.split == "test" else "train"
    data_dir = Path(args.data_dir)
    image_path = data_dir / f"{prefix}-images-idx3-ubyte"
    label_path = data_dir / f"{prefix}-labels-idx1-ubyte"
    if not image_path.is_file() or not label_path.is_file():
        parser.error(
            f"MNIST files are missing under {data_dir}; "
            "run tools/download_mnist.sh first"
        )

    images = image_path.read_bytes()
    labels = label_path.read_bytes()
    if read_u32(images, 0) != 2051 or read_u32(labels, 0) != 2049:
        raise SystemExit("invalid MNIST IDX magic number")

    image_count = read_u32(images, 4)
    label_count = read_u32(labels, 4)
    rows = read_u32(images, 8)
    columns = read_u32(images, 12)
    if image_count != label_count or len(images) != 16 + image_count * rows * columns:
        raise SystemExit("inconsistent or truncated MNIST IDX files")
    if len(labels) != 8 + label_count:
        raise SystemExit("inconsistent or truncated MNIST label file")
    if args.start + args.count > image_count:
        parser.error(f"requested samples exceed the {image_count}-sample split")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_lines = ["index\tlabel\tfile"]
    pixel_count = rows * columns
    for index in range(args.start, args.start + args.count):
        label = labels[8 + index]
        offset = 16 + index * pixel_count
        pixels = images[offset : offset + pixel_count]
        filename = (
            f"{args.dataset_name}-{args.split}-{index:05d}-label-{label}.png"
        )
        write_grayscale_png(output_dir / filename, pixels, columns, rows)
        manifest_lines.append(f"{index}\t{label}\t{filename}")
        print(f"{index}: label {label} -> {output_dir / filename}")

    (output_dir / "manifest.tsv").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8"
    )
    print(f"Manifest: {output_dir / 'manifest.tsv'}")


if __name__ == "__main__":
    main()
