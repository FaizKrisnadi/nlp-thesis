# nlp-thesis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Can a transformer learn my thesis labels? Fine-tuning mBERT, mDeBERTa and XLM-R on the labelled articles from my master's thesis, *Does the Label Matter?*, with a TF-IDF baseline, a truncation test, and a re-read of the misses.

Labels, codebook, and prompts: [FaizKrisnadi/master-thesis](https://github.com/FaizKrisnadi/master-thesis). The article text is private and not in this repo. The split CSVs are not included either, since they contain article text; only the split counts in `data/splits/split_stats.json` are. To reproduce the splits, join the public labels to your own licensed copy of the corpus with `prepare_data.py`; see the Data section below.

---

## At a glance (20 December 2026)

| | |
|---|---|
| Articles | 753 labelled, from Kompas, Tempo and The Jakarta Post, 2013 to 2024 |
| Languages | English 530, Indonesian 223 |
| Split | 527 train, 113 validation, 113 test |
| Models compared | TF-IDF, mBERT, mDeBERTa-v3 base, XLM-R base, XLM-R large |
| Training runs | 180: 10 on a Mac, 170 on Google Colab |
| GPUs | NVIDIA L4, 24 GB (50 runs) and NVIDIA T4, 16 GB (120 runs) |

XLM-R large reproduces the thesis labels best: macro F1 0.784 on frame and 0.775 on stance, averaged over five training runs with different random seeds. A TF-IDF word counter scores 0.685 and 0.628. The smaller transformers do not clearly beat the word counter.

This replaces my November conclusion, which rested on one run per model and said a further model would not change the picture. It did.

## The question

My thesis, *Does the Label Matter?*, coded 762 articles from Kompas, Tempo, and The Jakarta Post, 2013 to 2024, with a codebook and LLM-assisted labelling. Each article got one frame, F1 to F5, and one stance, Supportive, Neutral, or Opposed. The thesis validated the labels by checking agreement between models: ChatGPT and Claude agreed 81% on frame and 72% on stance on a fixed 100-article set.

That answers whether LLMs agree with each other. It leaves open a different question: can those labels be learned from the text alone by a trained model? This project tests that.

## Data

The clean corpus has 785 rows. Joining it to the thesis labels gives 753 articles with both text and labels. Nine labelled articles have no text in the clean corpus, and 32 clean rows have no label.

The corpus is bilingual: English 555 (70.7%), Indonesian 230 (29.3%). Of the 753 labelled articles, 530 are English and 223 Indonesian. The splits are fixed, seed 42, 70/15/15, stratified by frame: 527 train, 113 validation, 113 test.

Label counts on the 753: frame F1 288, F5 192, F4 143, F2 110, F3 29; stance Supportive 306, Neutral 274, Opposed 182. F3 is only 3.8% of the data, so its scores are noisy.

One important note: the codebook behind the labels is mine; an LLM applied it to the articles. A human audit checked a targeted set of high-disagreement cases, but the corpus was not independently labelled by humans, so the labels are not human gold. Every score below measures fidelity to the thesis labeller, not accuracy against human truth. Do not compare test accuracy directly with the thesis inter-model agreement numbers.

## Method

### First round, November: one run per setting

Baseline first. TF-IDF, word 1 to 2 grams, 10,000 features, balanced logistic regression, on the full text.

Then multilingual BERT, `bert-base-multilingual-cased`, as two separate single-task models, one for frame and one for stance. Learning rate 2e-5, batch size 16, 4 epochs, AdamW, class weights from the training split.

Two input versions, same 512-token budget, same model, same splits, same hyperparameters:

- Head only: the first 512 tokens of each article.
- Head plus tail: the first 255 tokens plus the last 255 tokens.

Then XLM-R, `xlm-roberta-base`, head only, as two separate single-task models. Three configs per task: A, learning rate 2e-5, 4 epochs; B, learning rate 2e-5, 6 epochs; C, learning rate 3e-5, 4 epochs. Batch size 16, max length 512, AdamW, class weights from the training split. For each task I picked the config with the best macro F1 on validation, then evaluated that config once on test. Frame picked C, validation macro F1 0.685 against 0.601 for A and 0.679 for B. Stance picked B, validation macro F1 0.574 against 0.523 for A and 0.567 for C.

### Second round, December: five seeds per setting

One run can be lucky or unlucky, so I repeated the comparison with five random seeds per setting and added two models, `xlm-roberta-large` and `microsoft/mdeberta-v3-base`. XLM-R large, mBERT and mDeBERTa were each tried at two learning rates and two training lengths (6 and 10 epochs). XLM-R base kept the settings picked in November. For each model and task I chose the setting with the best mean macro F1 on validation, then reported that setting on test. All of these runs use the first 512 tokens and an effective batch size of 16.

| Model | Frame setting | Stance setting |
|---|---|---|
| XLM-R base | lr 3e-5, 4 epochs | lr 2e-5, 6 epochs |
| mBERT | lr 3e-5, 10 epochs | lr 2e-5, 10 epochs |
| mDeBERTa-v3 base | lr 3e-5, 6 epochs | lr 2e-5, 10 epochs |
| XLM-R large | lr 1e-5, 10 epochs | lr 2e-5, 6 epochs |

The reasoning column from the thesis labels was never used as input. It is a label-justifying summary written after labelling, so it leaks the label. Splits were locked, and nothing was tuned on test data.

One correction during the work: I started with IndoBERT, then checked the corpus language, found it bilingual, and switched to multilingual BERT. The IndoBERT run was stopped and superseded.

## Results

Test set n=113, same split for every model. Transformer scores are the mean and standard deviation over five seeds. TF-IDF is one run.

| Model | Frame accuracy | Frame macro F1 | Stance accuracy | Stance macro F1 |
|---|---|---|---|---|
| TF-IDF baseline | 0.699 | 0.685 | 0.646 | 0.628 |
| XLM-R base | 0.669 ± 0.071 | 0.669 ± 0.115 | 0.720 ± 0.053 | 0.710 ± 0.063 |
| mBERT | 0.731 ± 0.017 | 0.728 ± 0.034 | 0.644 ± 0.037 | 0.620 ± 0.046 |
| mDeBERTa-v3 base | 0.763 ± 0.036 | 0.704 ± 0.099 | 0.719 ± 0.017 | 0.713 ± 0.017 |
| **XLM-R large** | **0.775 ± 0.033** | **0.784 ± 0.045** | **0.773 ± 0.030** | **0.775 ± 0.032** |

![Test accuracy and macro F1 by model, frame and stance](figures/results-overview.svg)

*Test set n=113. Error bars are one standard deviation over five seeds. The y-axis starts at 0.5.*

To check whether a lead over TF-IDF could come from the choice of 113 test articles, I resampled those articles 2,000 times. For XLM-R large, the 95% interval for its macro F1 lead is 0.006 to 0.235 on frame and 0.061 to 0.244 on stance. The stance lead is clear; the frame lead only just excludes zero. For the other three transformers, the interval includes zero on both tasks.

Per-class F1, frame:

| Class | TF-IDF | XLM-R large |
|---|---|---|
| F1 | 0.737 | 0.759 ± 0.037 |
| F2 | 0.714 | 0.783 ± 0.041 |
| F3 | 0.750 | 0.855 ± 0.102 |
| F4 | 0.444 | 0.681 ± 0.079 |
| F5 | 0.781 | 0.841 ± 0.022 |

Per-class F1, stance:

| Class | TF-IDF | XLM-R large |
|---|---|---|
| Supportive | 0.787 | 0.825 ± 0.024 |
| Neutral | 0.521 | 0.704 ± 0.061 |
| Opposed | 0.576 | 0.795 ± 0.019 |

The largest gains are on the classes TF-IDF handles worst: F4, governance and environmental justice, on frame, and Opposed and Neutral on stance. The test set has only 4 F3 articles, so the F3 score is fragile.

By language, XLM-R large has a macro F1 of 0.712 ± 0.067 in English and 0.757 ± 0.051 in Indonesian on frame, and 0.751 ± 0.014 and 0.770 ± 0.083 on stance. mBERT is still weak on Indonesian stance, at 0.550 ± 0.103. Only 33 test articles are Indonesian, so these splits are indicative.

### What changed from the first round

The November scores came from single runs:

| Task | Model | Accuracy | Macro F1 |
|---|---|---|---|
| Frame | mBERT, head only | 0.664 | 0.655 |
| Frame | mBERT, head plus tail | 0.646 | 0.628 |
| Frame | XLM-R base | 0.673 | 0.707 |
| Stance | mBERT, head only | 0.646 | 0.631 |
| Stance | mBERT, head plus tail | 0.628 | 0.620 |
| Stance | XLM-R base | 0.673 | 0.642 |

The XLM-R base frame score of 0.707 does not hold up as a typical result. Over five seeds the same settings average 0.669, with a standard deviation of 0.115, so that run was above average. Its stance score of 0.642 was below the five-seed average of 0.710.

## Where it still fails

F4 remains the weakest frame class and Neutral the weakest stance class. XLM-R large gets between 11 and 15 of the 22 F4 articles right, depending on the seed, and between 24 and 36 of the 43 Neutral articles. In November, mBERT got 8 and 19.

![XLM-R large frame confusion matrix, test set](figures/xlmr-frame-confusion.svg)

*XLM-R large frame confusion matrix, test set n=113, average count over five seeds. Rows are true labels, columns are predictions.*

Cutting articles at 512 tokens does not explain the errors. I trained XLM-R large on the start of each article only, and on the start plus the end, with the same 512-token budget and five seeds each. Frame macro F1 was 0.778 with the start only and 0.768 with both; stance was 0.766 and 0.773. These gaps are much smaller than the variation between seeds. (The start-only scores differ slightly from the results table because this comparison was trained separately, on a T4.) In November I reported that adding the end made mBERT worse, but that was one run per version.

I also have to withdraw a claim. In November I compared the 81% frame agreement between ChatGPT and Claude with mBERT's 66% test accuracy and concluded that the labels are easier to reproduce by prompting a big model than by learning them from text. XLM-R large now reaches 78% on frame and 77% on stance, against 81% and 72% agreement between the two LLMs. The two kinds of score use different articles and measure different things, so they cannot rank the approaches, but the large gap I built that conclusion on is gone.

## The re-read

Indonesian stance was the worst cell, so I re-read the 12 Indonesian Neutral test articles that mBERT got wrong in November, 9 predicted Opposed and 3 predicted Supportive, and judged each against the stance codebook. The codebook judges the article's dominant evaluative direction, not isolated phrases, and process reporting on delays or negotiations can still be Neutral if it stays mainly descriptive.

The labels held up in 11 of 12. The one exception was a 2024 election piece where the second half foregrounds a cost overrun, food estate waste, and debt dependence, so the model's Opposed call is defensible there, and the article is borderline.

The pattern across the 11 is consistent. These are descriptive, process-oriented articles about delays, costs, and land acquisition. The model reads the negative surface vocabulary and calls Opposed, or reads the progress and calls Supportive, while the codebook's dominant-direction rule keeps them Neutral. The model cues on local vocabulary instead of the article's overall direction. That is a gap in what mBERT learned from 527 training articles, not evidence the labels are wrong.

The second round supports that reading. On 8 of these 12 articles, at least three of the five XLM-R large runs predict Neutral, with the same training data and the same labels. Two articles are still missed by all five runs.

## What I learned

Run the simple baseline first, and run every model more than once. On 527 training articles, a word counter holds its own against three of the four transformers. With single runs, I could not tell a better model from a lucky seed: XLM-R base alone varies by 0.115 in frame macro F1.

Model size mattered more than I expected. XLM-R large has the same training articles, labels and input length as XLM-R base, and it is the only model with a clear lead over TF-IDF. I had written that another model would move the numbers by a couple of articles, and I was wrong.

An overall score hides differences by language and task. mBERT averages above the word counter on frame, level with it on stance, and below it on Indonesian stance.

## Limitations

The test set has 113 articles, 33 of them Indonesian, so per-language and per-class numbers are indicative. The codebook is mine, but the labels were produced by an LLM applying it, not by independent human annotation. All scores come from one fixed split, so the five seeds show how much training varies, not how much the choice of training articles matters. The same test set was also used in both rounds. XLM-R base was run at one setting per task in the second round, while the other transformers had four to choose from. The re-read had a single reader and 12 articles, and one of them is borderline.

## What next

Human gold labels for a subset, so the ceiling is measured against human judgment rather than the labeller. Repeated splits, to see how much the scores depend on which articles are held out. A sliding window, so the model sees the whole article. And interpretability work on the Neutral versus Opposed boundary, to show which words push the model across it.

## Reproducibility

Code: `prepare_data.py`, `train.py`, `evaluate.py`, `baseline_tfidf.py` in this repo.

First, build the splits. The labels come from the thesis repo, `data/processed/coded_outputs.csv`; the texts are your own licensed copy of the corpus, which is private and not in this repo:

```bash
python3 prepare_data.py --labels <path-to-coded_outputs.csv> --texts <path-to-private-texts.csv> --out_dir data/splits
```

This writes `train.csv`, `val.csv`, `test.csv`, and `split_stats.json` into `data/splits/`, with the fixed 70/15/15 split, seed 42, stratified by frame. The split CSVs contain article text, so they stay out of the repo; only `split_stats.json` is committed.

Then train with `python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/mbert-frame`, and the same for stance. Add `--input_mode head_tail` for the head-plus-tail version. XLM-R: `python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-frame-C --model_name xlm-roberta-base --lr 3e-5 --epochs 4`, and stance with `--task stance --output_dir outputs/xlmr-stance-B --epochs 6`. Evaluate with `evaluate.py` on `data/splits/test.csv`.

The five-seed runs are in `outputs/colab-grid/`: `runs.csv` has the settings, GPU, seed and scores of all 170 Colab runs, and `selected_test_predictions.csv` has the test predictions behind the results table. `python3 summarize_grid.py` recomputes the five-seed scores and intervals in this README from those two files.

Those runs used an earlier version of `train.py`, which kept the checkpoint with the lowest validation loss; the version here keeps the one with the best validation macro F1. Most also used mixed precision, and most T4 runs reached batch 16 by accumulating two batches of 8. Training again with this repo should therefore give similar scores, not identical ones. For XLM-R large on frame: `python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-large-frame --model_name xlm-roberta-large --lr 1e-5 --epochs 10 --seed 11`.

The figures in this README are generated from the metrics in `outputs/` with `python3 figures/make_figures.py`.

The article text in `data/` is private and not in this repo. Splits, labels, metrics, confusion matrices, and the error analysis are in `data/splits/`, `outputs/`, and `outputs/error-analysis/`.
