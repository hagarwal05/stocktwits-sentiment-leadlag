"""Fetch the prepared data release instead of re-running the downloads (~1 hour).

The release (GitHub Releases on this repo, tag `data-v1`) holds the processed files built by
scripts/build_dataset.py plus prices and events. It does not include the third-party benchmark
sets (run scripts/download_benchmarks.py for those) or any raw archive files.

usage: python scripts/fetch_data.py [--tag data-v1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from sentlead.config import ROOT

REPO = "hagarwal05/stocktwits-sentiment-leadlag"
ASSET = "sentlead-data.tar"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="data-v1")
    args = ap.parse_args()
    base = f"https://github.com/{REPO}/releases/download/{args.tag}"
    manifest = json.loads(urllib.request.urlopen(f"{base}/manifest.json").read())

    with tempfile.TemporaryDirectory() as tmp:
        tar_path = Path(tmp) / ASSET
        print(f"downloading {base}/{ASSET} ({manifest['bytes'] / 1e6:.0f} MB)")
        urllib.request.urlretrieve(f"{base}/{ASSET}", tar_path)
        if sha256(tar_path) != manifest["sha256"]:
            raise SystemExit("checksum mismatch; delete and retry")
        with tarfile.open(tar_path) as tar:
            tar.extractall(ROOT, filter="data")
    print("extracted:", *manifest["files"], sep="\n  ")


if __name__ == "__main__":
    main()
