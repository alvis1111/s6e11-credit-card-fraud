"""Create the private Kaggle dataset through the legacy create/zip endpoint.

The 2.x CLI hangs at 0% on this host (its resumable-blob client never leaves the start state), while
www.kaggle.com answers. This posts the same zip the CLI would build to the legacy endpoint.

Usage: python upload_dataset.py            # dry-run: build the zip and print its hash
       python upload_dataset.py --send     # actually create the dataset
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import requests

EXP = Path(__file__).resolve().parents[1]
SRC = EXP / "data" / "kernel_input"
ZIP = EXP / "data" / "s6e11-primary-oof-2026-11-19.zip"
CREDS = Path.home() / ".kaggle" / "kaggle.json"


def build_zip() -> None:
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("dataset-metadata.json", "primary_oof.npy", "folds.npy", "manifest.json"):
            z.write(SRC / name, name)
    print("zip", ZIP.stat().st_size, "sha256", hashlib.sha256(ZIP.read_bytes()).hexdigest())


def send() -> None:
    creds = json.loads(CREDS.read_text(encoding="utf-8"))
    with ZIP.open("rb") as fh:
        r = requests.post(
            "https://www.kaggle.com/api/v1/datasets/create/zip",
            auth=(creds["username"], creds["key"]),
            files={"file": (ZIP.name, fh, "application/zip")},
            timeout=180,
        )
    print(r.status_code)
    print(r.text[:800])


if __name__ == "__main__":
    build_zip()
    if "--send" in sys.argv:
        send()
