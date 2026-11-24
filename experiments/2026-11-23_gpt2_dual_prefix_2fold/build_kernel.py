"""Build the single-file Kaggle script: lm_nat (minus its Windows-only __main__) + lm_dual."""

from pathlib import Path

exp = Path(__file__).resolve().parent
src = (exp / "scripts" / "lm_nat.py").read_text(encoding="utf-8")
dual = (exp / "scripts" / "lm_dual.py").read_text(encoding="utf-8")

marker = 'if __name__ == "__main__":'
nat_body = src.split(marker)[0].rstrip() + "\n"
dual_body = dual.replace("import lm_nat as L\n", "").replace("from __future__ import annotations\n", "")
dual_body = dual_body.split('if __name__ == "__main__":')[0].rstrip() + "\n"

prelude = '''import os
os.environ.setdefault("NATURAL", "1")
os.environ.setdefault("TAG", "nat1")
os.environ.setdefault("LM_WORK", "/kaggle/working")

'''
middle = "\nL = sys.modules[__name__]\n\n"

tail_tpl = '''

if __name__ == "__main__":
    sys.argv = ["train.py", "--fold", "%d", "--k", "3",
                "--ckpt", "/kaggle/input/s6e11-nat1-lm-checkpoints",
                "--out", "/kaggle/working"]
    main()
'''

for fold in (0, 1):
    k = exp / f"kernel_fold{fold}"
    k.mkdir(exist_ok=True)
    (k / "train.py").write_text(prelude + nat_body + middle + dual_body + tail_tpl % fold, encoding="utf-8")
    print(k / "train.py", len((k / "train.py").read_text(encoding="utf-8")))
