# XLM-R run report (for Muse)

Date: 2026-11-07. Brief: `GLM-ZCODE-BRIEF-XLMR.md`. All numbers from
`metrics.json` files written by `evaluate.py`; nothing hand-computed.
Model `xlm-roberta-base`, head-only input (default `--input_mode head`,
never `head_tail`), batch size 16, max length 512, AdamW, class weights
computed in `train.py` as before. Splits, labels, and evaluation metric
unchanged. No config outside the A/B/C grid was trained. The `reasoning`
column was not used. No article text leaves this project.

## 1. Task 1 confirmation

- `train.py` accepts `--model_name` (default `bert-base-multilingual-cased`)
  and `--input_mode {head,head_tail}` (default `head`): `train.py:73,78`.
- `evaluate.py` accepts `--input_mode {head,head_tail}` (`evaluate.py:39`)
  and takes `--model_dir` (the trained model directory) instead of
  `--model_name`; the brief's evaluation commands do not pass
  `--model_name`, so this matches the required interface.

## 2. Exact commands run

`python3` below is the project venv interpreter `.venv/bin/python`
(Python 3.9.6, torch 2.8.0, transformers 4.57.6, device = MPS).

Training (frame):

```bash
python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-frame-A --model_name xlm-roberta-base --lr 2e-5 --epochs 4
python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-frame-B --model_name xlm-roberta-base --lr 2e-5 --epochs 6
python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-frame-C --model_name xlm-roberta-base --lr 3e-5 --epochs 4
```

Training (stance):

```bash
python3 train.py --task stance --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-stance-A --model_name xlm-roberta-base --lr 2e-5 --epochs 4
python3 train.py --task stance --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-stance-B --model_name xlm-roberta-base --lr 2e-5 --epochs 6
python3 train.py --task stance --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-stance-C --model_name xlm-roberta-base --lr 3e-5 --epochs 4
```

Validation evaluation (all 6 configs, n=113):

```bash
python3 evaluate.py --task frame  --test_file data/splits/val.csv --model_dir outputs/xlmr-frame-A  --out_dir outputs/xlmr-frame-A/val
python3 evaluate.py --task frame  --test_file data/splits/val.csv --model_dir outputs/xlmr-frame-B  --out_dir outputs/xlmr-frame-B/val
python3 evaluate.py --task frame  --test_file data/splits/val.csv --model_dir outputs/xlmr-frame-C  --out_dir outputs/xlmr-frame-C/val
python3 evaluate.py --task stance --test_file data/splits/val.csv --model_dir outputs/xlmr-stance-A --out_dir outputs/xlmr-stance-A/val
python3 evaluate.py --task stance --test_file data/splits/val.csv --model_dir outputs/xlmr-stance-B --out_dir outputs/xlmr-stance-B/val
python3 evaluate.py --task stance --test_file data/splits/val.csv --model_dir outputs/xlmr-stance-C --out_dir outputs/xlmr-stance-C/val
```

Test evaluation (only the selected configs, one run each, n=113):

```bash
python3 evaluate.py --task frame  --test_file data/splits/test.csv --model_dir outputs/xlmr-frame-C  --out_dir outputs/xlmr-frame-C/eval
python3 evaluate.py --task stance --test_file data/splits/test.csv --model_dir outputs/xlmr-stance-B --out_dir outputs/xlmr-stance-B/eval
```

Unselected configs were never evaluated on test; the selection was made
from validation macro F1 before any test run and was not revisited.

## 3. Failed run (Task 10 note)

The first attempt to chain the 5 remaining trainings failed before any
training started, with:

```
train.py: error: argument --task: expected one argument
```

Cause: a zsh shell-scripting bug in my loop (`set -- $cfg` does not
word-split in zsh), not a model or data problem. Fix: re-ran the 5
trainings as explicit commands with no loop. Nothing about the split,
labels, model name, grid, or metric was changed. The error is preserved
in the session log; every training that appears in section 2 ran
successfully with exit code 0.

## 4. Validation results (n=113) and selection (Task 6-7)

| Config | lr / epochs | Frame val macro F1 | Stance val macro F1 |
|---|---|---|---|
| A | 2e-5 / 4 | 0.6005 | 0.5226 |
| B | 2e-5 / 6 | 0.6789 | **0.5744** |
| C | 3e-5 / 4 | **0.6846** | 0.5672 |

Val accuracy for reference — frame: A 0.6991, B 0.7522, C 0.7345;
stance: A 0.5664, B 0.6018, C 0.5841. (Full val `metrics.json` for all
6 configs are in `outputs/xlmr-*/val/metrics.json`.)

- **Frame: selected Config C** (lr 3e-5, 4 epochs), best validation
  macro F1 0.6846 vs B 0.6789 and A 0.6005. No tie. (C also edged B on
  macro F1 despite B's higher val accuracy — macro F1 is the selection
  criterion, and the brief's metric of record.)
- **Stance: selected Config B** (lr 2e-5, 6 epochs), best validation
  macro F1 0.5744 vs C 0.5672 and A 0.5226. No tie.

## 5. Test results for selected configs (n=113, one run each) (Task 8-9)

### Frame — XLM-R Config C (`outputs/xlmr-frame-C/eval/`)

- Accuracy **0.6726**, macro F1 **0.7070**, weighted F1 0.6655.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| F1 Economic Pragmatism | 0.786 | 0.512 | 0.620 | 43 |
| F2 Sovereignty and Debt | 0.609 | 0.875 | 0.718 | 16 |
| F3 Social and Identity Friction | 0.800 | 1.000 | 0.889 | 4 |
| F4 Governance and Environmental Justice | 0.500 | 0.545 | 0.522 | 22 |
| F5 Geopolitics and Alignment | 0.727 | 0.857 | 0.787 | 28 |

Confusion matrix (rows = true, cols = predicted,
`outputs/xlmr-frame-C/eval/confusion_matrix.csv`):

|      | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|
| F1 | 22 | 4 | 0 | 9 | 8 |
| F2 | 0 | 14 | 0 | 2 | 0 |
| F3 | 0 | 0 | 4 | 0 | 0 |
| F4 | 4 | 4 | 1 | 12 | 1 |
| F5 | 2 | 1 | 0 | 1 | 24 |

### Stance — XLM-R Config B (`outputs/xlmr-stance-B/eval/`)

- Accuracy **0.6726**, macro F1 **0.6420**, weighted F1 0.6380.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Supportive | 0.809 | 0.905 | 0.854 | 42 |
| Neutral | 0.800 | 0.279 | 0.414 | 43 |
| Opposed | 0.510 | 0.929 | 0.658 | 28 |

Confusion matrix (rows = true, cols = predicted,
`outputs/xlmr-stance-B/eval/confusion_matrix.csv`):

|            | Supportive | Neutral | Opposed |
|---|---|---|---|
| Supportive | 38 | 3 | 1 |
| Neutral | 7 | 12 | 24 |
| Opposed | 2 | 0 | 26 |

## 6. Comparison with mBERT head-only and TF-IDF (test n=113)

Headline numbers (accuracy / macro F1):

| Model | Frame | Stance |
|---|---|---|
| TF-IDF + logreg | 0.699 / 0.685 | 0.646 / 0.628 |
| mBERT head-only | 0.664 / 0.655 | 0.646 / 0.631 |
| XLM-R (selected: frame C, stance B) | 0.673 / 0.707 | 0.673 / 0.642 |

Per-class F1 side by side:

| Class | TF-IDF | mBERT | XLM-R |
|---|---|---|---|
| F1 | 0.737 | 0.639 | 0.620 |
| F2 | 0.714 | 0.651 | 0.718 |
| F3 | 0.750 | 0.727 | 0.889 |
| F4 | 0.444 | 0.444 | 0.522 |
| F5 | 0.781 | 0.812 | 0.787 |
| Supportive | 0.787 | 0.860 | 0.854 |
| Neutral | 0.521 | 0.500 | 0.414 |
| Opposed | 0.576 | 0.531 | 0.658 |

Verdicts:

- **Frame: XLM-R helped on macro F1, but did not beat TF-IDF on
  accuracy.** Macro F1 0.707 is the best of the three (+0.022 vs
  TF-IDF's 0.685, +0.052 vs mBERT's 0.655), driven by F3 and F4
  improvements. Accuracy 0.673 is below TF-IDF's 0.699 (mBERT was
  0.664). So the "transformers lose to TF-IDF" objection is now
  half-answered: a transformer finally wins the balanced metric, while
  TF-IDF keeps the raw-accuracy lead. Net: helped (macro F1, the
  selection metric), with the accuracy caveat above.
- **Stance: XLM-R helped.** Accuracy 0.673 and macro F1 0.642 are both
  the best of the three (+0.027 accuracy and +0.014 macro F1 vs
  TF-IDF; +0.027 and +0.011 vs mBERT). Same caveat: Opposed recall
  rises to 0.929 but Neutral recall collapses to 0.279 (24 of 43
  Neutral articles predicted Opposed) — the Neutral/Opposed boundary
  remains the hard part for every model.

Honest caveats: n=113 test rows; the differences are small (0.01-0.05
macro F1), from a single training run per config, so they are within
plausible seed noise and were not significance-tested (the brief's
protocol allows one test run per task, no re-picking, no extra configs).
F3 has only 4 test examples, so its 0.889 F1 is fragile. The scores
measure fidelity to the thesis labels, not independent gold labels.

## 7. Files for Muse

- Validation metrics (all 6): `outputs/xlmr-{frame,stance}-{A,B,C}/val/metrics.json`
  (+ `confusion_matrix.csv`, `predictions.csv` alongside).
- Test metrics (selected 2): `outputs/xlmr-frame-C/eval/metrics.json`,
  `outputs/xlmr-frame-C/eval/confusion_matrix.csv`,
  `outputs/xlmr-stance-B/eval/metrics.json`,
  `outputs/xlmr-stance-B/eval/confusion_matrix.csv`.
- This report: `outputs/XLMR-RUN-REPORT.md`.
- Trained model dirs: `outputs/xlmr-frame-{A,B,C}/`, `outputs/xlmr-stance-{A,B,C}/`
  (best checkpoint by val eval loss, per `train.py`'s
  `load_best_model_at_end`).
