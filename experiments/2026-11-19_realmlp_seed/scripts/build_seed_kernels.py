"""Build the two seed-2027 RealMLP notebooks as Kaggle kernels (2026-11-19).

Changes applied to the archived public notebooks, and nothing else:
  * model seed 42 -> 2027 (seed_everything + the model's random_state parameter);
  * the fold split and the target encoder stay at 42, so the OOF rows line up with ours;
  * input path -> /kaggle/input/playground-series-s6e11 (with the old path as fallback);
  * outputs renamed with _seed2027 so they cannot be confused with the originals;
  * PyTabKit pinned to 1.8.0 (the version the archived run reported).
"""

from __future__ import annotations

import json
from pathlib import Path

SRC = Path(r"C:/Users/GEM07/OneDrive/Desktop/s6e11-credit-card-fraud/experiments/2026-11-18_realmlp_v5_v28_transfer/data")
EXP = Path(r"C:/Users/GEM07/OneDrive/Desktop/s6e11-credit-card-fraud/experiments/2026-11-19_realmlp_seed")
OLD_BASE = "/kaggle/input/competitions/playground-series-s6e11"
NEW_READ = ('import os\n'
            'BASE = "/kaggle/input/playground-series-s6e11"\n'
            'if not os.path.exists(BASE):\n'
            '    BASE = "/kaggle/input/competitions/playground-series-s6e11"\n'
            'train = pd.read_csv(f"{BASE}/train.csv")\n'
            'test = pd.read_csv(f"{BASE}/test.csv")')


def rewrite(nb_path: Path, out_path: Path, subs: list[tuple[str, str, int]]) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    counts = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell.get("source", []))
        for old, new, expected in subs:
            n = src.count(old)
            if n:
                counts[old] = counts.get(old, 0) + n
                src = src.replace(old, new)
        cell["source"] = src.splitlines(keepends=True)
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    # v5 / PyTabKit
    d5 = EXP / "kernels" / "pytabkit"
    d5.mkdir(parents=True, exist_ok=True)
    c5 = rewrite(
        SRC / "v5" / "ps-s6-e11-realmlp-pytabkit.ipynb", d5 / "kernel.ipynb",
        [("seed_everything(42)", "seed_everything(2027)", 1),
         ("'random_state': 42,", "'random_state': 2027,", 1),
         ("!pip install -q pytabkit", "!pip install -q pytabkit==1.8.0", 1),
         ('train = pd.read_csv("/kaggle/input/competitions/playground-series-s6e11/train.csv")\ntest = pd.read_csv("/kaggle/input/competitions/playground-series-s6e11/test.csv")',
          NEW_READ, 1),
         ("oof_df.to_csv('oof_preds.csv', index=False)", "oof_df.to_csv('oof_preds_seed2027.csv', index=False)", 1),
         ("sub.to_csv('submission.csv', index=False)", "sub.to_csv('submission_seed2027.csv', index=False)", 1)])
    meta5 = {"id": "elvisgem/s6e11-realmlp-pytabkit-seed2027", "title": "S6E11 RealMLP PyTabKit seed2027",
             "code_file": "kernel.ipynb", "language": "python", "kernel_type": "notebook",
             "is_private": True, "enable_gpu": True, "enable_internet": True,
             "competition_sources": ["playground-series-s6e11"]}
    (d5 / "kernel-metadata.json").write_text(json.dumps(meta5, indent=2), encoding="utf-8")

    # v28 / PyTorch
    d28 = EXP / "kernels" / "pytorch"
    d28.mkdir(parents=True, exist_ok=True)
    c28 = rewrite(
        SRC / "v28" / "ps-s6-e11-realmlp-pytorch.ipynb", d28 / "kernel.ipynb",
        [("seed_everything(42)", "seed_everything(2027)", 1),
         ('"random_state": 42,', '"random_state": 2027,', 1),
         ('train = pd.read_csv("/kaggle/input/competitions/playground-series-s6e11/train.csv")\ntest = pd.read_csv("/kaggle/input/competitions/playground-series-s6e11/test.csv")',
          NEW_READ, 1),
         ("oof_df.to_csv('oof_preds.csv', index=False)", "oof_df.to_csv('oof_preds_seed2027.csv', index=False)", 1),
         ("sub.to_csv('submission.csv', index=False)", "sub.to_csv('submission_seed2027.csv', index=False)", 1)])
    meta28 = {"id": "elvisgem/s6e11-realmlp-pytorch-seed2027", "title": "S6E11 RealMLP PyTorch seed2027",
              "code_file": "kernel.ipynb", "language": "python", "kernel_type": "notebook",
              "is_private": True, "enable_gpu": True, "enable_internet": True,
              "competition_sources": ["playground-series-s6e11"]}
    (d28 / "kernel-metadata.json").write_text(json.dumps(meta28, indent=2), encoding="utf-8")

    print(json.dumps({"v5_substitutions": c5, "v28_substitutions": c28}, indent=2))


if __name__ == "__main__":
    main()
