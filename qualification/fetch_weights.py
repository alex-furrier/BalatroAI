"""Fetch the published inference checkpoint and verify it before use."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

SHA = "21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0"
NAME = "balatroai-net-SP320M.pt"
URL = "https://github.com/Forkei/BalatroAI/releases/download/v0.1.0/" + NAME


def ensure(path):
    path = Path(path)
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            data = response.read(29_404_365)
    if len(data) != 29_404_364 or hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError(
            "Release file size or SHA-256 differs from the publisher's manifest"
        )
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".partial")
        temp.write_bytes(data)
        temp.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(SHA, ensure(args.path))
