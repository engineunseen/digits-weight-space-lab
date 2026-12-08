#!/usr/bin/env python3
"""
Download official MNIST dataset files (LeCun et al., 1998) from the PyTorch S3 mirror
and record SHA-256 hashes for full reproducibility.
"""

import gzip
import hashlib
import json
import os
import urllib.request

MIRROR_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = [
    ("train-images-idx3-ubyte.gz", "60,000 training images (28x28 uint8)"),
    ("train-labels-idx1-ubyte.gz", "60,000 training labels (0-9 uint8)"),
    ("t10k-images-idx3-ubyte.gz", "10,000 test images (28x28 uint8)"),
    ("t10k-labels-idx1-ubyte.gz", "10,000 test labels (0-9 uint8)"),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(root, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    manifest = {
        "dataset": "MNIST",
        "citation": "Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11):2278-2324, 1998.",
        "canonical_url": "http://yann.lecun.com/exdb/mnist/",
        "mirror_url": MIRROR_BASE,
        "files": {},
    }

    for filename, description in FILES:
        dest = os.path.join(raw_dir, filename)
        url = MIRROR_BASE + filename
        if not os.path.exists(dest):
            print(f"Downloading {url} -> {dest} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "MNIST-Reference-Bench/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                gz_bytes = resp.read()
            with open(dest, "wb") as f:
                f.write(gz_bytes)
        else:
            print(f"Using existing {dest}")
            with open(dest, "rb") as f:
                gz_bytes = f.read()

        raw_bytes = gzip.decompress(gz_bytes)
        manifest["files"][filename] = {
            "description": description,
            "source_url": url,
            "gz_size_bytes": len(gz_bytes),
            "gz_sha256": sha256_bytes(gz_bytes),
            "raw_size_bytes": len(raw_bytes),
            "raw_sha256": sha256_bytes(raw_bytes),
        }
        print(f"  {filename}: gz_sha256={manifest['files'][filename]['gz_sha256'][:16]}... raw_bytes={len(raw_bytes)}")

    hashes_path = os.path.join(root, "hashes.json")
    with open(hashes_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Wrote {hashes_path}")


if __name__ == "__main__":
    main()
