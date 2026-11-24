"""Assemble the Kaggle kernel (payload + metadata) from the template."""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
TEMPLATE = EXP / "scripts" / "kernel_template.py"
PRIMARY = EXP / "data" / "kernel_input" / "primary_oof.npy"
KDIR = EXP / "kaggle_kernel"


def main() -> None:
    score = np.load(PRIMARY).astype(np.float64)
    rank = np.argsort(np.argsort(score)).astype(np.uint16)
    payload = base64.b64encode(zlib.compress(rank.tobytes(), 9)).decode("ascii")
    code = TEMPLATE.read_text(encoding="utf-8").replace("@@PRIMARY_RANK_B64@@", payload)
    KDIR.mkdir(parents=True, exist_ok=True)
    (KDIR / "amount_rarity.py").write_text(code, encoding="utf-8")
    meta = {
        "id": "elvisgem/s6e11-amount-rarity-screen",
        "title": "S6E11 amount rarity screen",
        "code_file": "amount_rarity.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "competition_sources": ["playground-series-s6e11"],
        "dataset_sources": [],
        "kernel_sources": [],
    }
    (KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("payload chars", len(payload), "code bytes", (KDIR / "amount_rarity.py").stat().st_size)


if __name__ == "__main__":
    main()
