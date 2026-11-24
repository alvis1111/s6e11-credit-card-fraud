"""Inventory local files against the pins published in goodpjw's Ladder Meets Stack kernel."""

import hashlib
from pathlib import Path

ROOT = Path("C:/Users/GEM07/OneDrive/Desktop/s6e11-credit-card-fraud")
PINS = {
    "bundle: rank1_q17_streams.npz": ("0fe4ab1263a673c8065d7145590b92da440263161bf860ce45f2976b5c4fa56f", "rank1_q17_streams.npz"),
    "wide_oof: wide_lm_stack_nested.npy": ("69375871698f1adf2b4c666fc7f5180edf00ac6836668353b8e7e4ca43eb2722", "wide_lm_stack_nested.npy"),
    "wide_te: wide_lm_stack_test.npy": ("b37471e6c34a50715284e807d68e15e5f3ad033e72400904f27876b24041f8cc", "wide_lm_stack_test.npy"),
    "l7f_te: lm7_test_5fold.npy": ("68639fec79f081e97d40185443fa3903c9db3e62698abb01dfe31dcee217462a", "lm7_test_5fold.npy"),
    "lm_te: megalm_test_sha3168.npy": ("3168779be644a530c6bdc4c141cae168bfc2feb01ac21090c917cc978a7687d3", "megalm_test_sha3168.npy"),
    "g26_te: gpt2_s2026_test_5fold.npy": ("cea5f578ddf9118d7ea47ea38e2591ea66102ab2ce9aff37f5586c81adfbaa0e", "gpt2_s2026_test_5fold.npy"),
    "S: alexchilton_v23_submission.csv": ("36686835b6ca3bd805ef578fc50cd62b3cbbe4d2a70275e50d6c38c072d4ad77", "alexchilton_v23_submission.csv"),
    "A: asteriospanoras_v11_submission.csv": ("9ecd6ea1ed92bfaa69e609d5ad2d95f039d7728e1b797f4b537a948399c463fc", "asteriospanoras_v11_submission.csv"),
    "O: areebali_v22_submission.csv": ("b08485cffab7f66cac99ff7872c8d1d1563128c6d63d88f26dc72452feb1ce14", "areebali_v22_submission.csv"),
    "B: bhuvannr_step10_submission.csv": ("ce020d84c6279f5946f94983db6fe68b96a0dd96b5809d0a96ecd263fe586703", "bhuvannr_step10_submission.csv"),
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


index: dict[str, list[Path]] = {}
for p in ROOT.rglob("*"):
    if p.is_file() and p.suffix in {".npy", ".npz", ".csv"}:
        index.setdefault(p.name, []).append(p)

print(f"indexed {sum(len(v) for v in index.values())} files\n")
for label, (digest, name) in PINS.items():
    hits = index.get(name, [])
    if not hits:
        print(f"MISSING  {label}")
        continue
    match = [p for p in hits if sha(p) == digest]
    if match:
        print(f"OK       {label}  -> {match[0].relative_to(ROOT)}")
    else:
        print(f"MISMATCH {label}  ({len(hits)} local copies, none match)")
        for p in hits[:3]:
            print(f"           {p.relative_to(ROOT)}  {sha(p)[:16]}")
