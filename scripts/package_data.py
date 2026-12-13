"""Package processed data for a GitHub release (maintainers only; see scripts/fetch_data.py).

Creates dist/sentlead-data.tar and dist/manifest.json, then upload with:
    gh release create data-v1 dist/sentlead-data.tar dist/manifest.json --title "Data v1" --notes-file dist/NOTES.md
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

from sentlead.config import ROOT, load_config

INCLUDE = [
    "data/processed/posts.parquet",
    "data/processed/panel_counts.parquet",
    "data/processed/extractor_train.parquet",
    "data/processed/extractor_dev.parquet",
    "data/prices/prices_daily.csv",
    "data/events/earnings_events.csv",
]


def main():
    load_config()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    tar_path = dist / "sentlead-data.tar"
    with tarfile.open(tar_path, "w") as tar:
        for rel in INCLUDE:
            tar.add(ROOT / rel, arcname=rel)  # parquet is already compressed
    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    manifest = {"files": INCLUDE, "bytes": tar_path.stat().st_size, "sha256": digest}
    (dist / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
