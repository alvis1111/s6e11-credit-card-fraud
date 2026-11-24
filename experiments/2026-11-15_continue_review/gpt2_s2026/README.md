# S6E11 target-first GPT-2, seed 2026

A second seed of the target-first GPT-2 classifier (Chris Deotte's S6E10 recipe), trained by us with the public code
(github.com/Matapanino/s6e11-gpt2-target-first, MIT) that produced masayakawamata's
[GPT-2 target-first OOF](https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof). Same settings, seed 2026:
a replica of the generator trained on the original 20k rows, then one fine-tuned model per fold, rows written label first with
shuffled column order, scored as log-sum-exp over 10 column orders of log p(row | True) minus the same for False,
plus the fold's training prior log-odds.

Folds: StratifiedKFold(5, shuffle=True, random_state=42) on train.csv (identical to masayakawamata's fold_ids.npy).

* `gpt2_s2026_oof_5fold.npy`: shape (699960,), train.csv order, out-of-fold log-odds. 5-fold AUC **0.950140**
  (folds 0.94919 / 0.95037 / 0.95524 / 0.95021 / 0.94586); masayakawamata's seed: 0.950027, rank correlation 0.989.
* `gpt2_s2026_test_5fold.npy` (added 15 Nov): shape (299984,), test.csv order, the **mean of the five fold models'** log-odds
  (10 orders each). Rank correlation with the fold-0 file 0.9977, with masayakawamata's test predictions 0.9933
  (the fold-0 file: 0.9914). Use this one.
* `gpt2_s2026_test_f0.npy`: shape (299984,), test.csv order, log-odds from the **fold-0 model** alone (10 orders).
  Unchanged, kept for notebooks that already read it.

CC0. Credit to masayakawamata and Matapanino for the code and the first seed, and to Chris Deotte for the recipe.
