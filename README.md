# nlp-thesis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Can a transformer learn my thesis labels? Fine-tuning multilingual BERT and XLM-R on the labelled articles from my master's thesis, *Does the Label Matter?*, with a TF-IDF baseline, a truncation test, and a hand re-read of the misses.

Labels, codebook, and prompts: [FaizKrisnadi/master-thesis](https://github.com/FaizKrisnadi/master-thesis). The article text is private and not in this repo. The split CSVs are not included either, since they contain article text; only the split counts in `data/splits/split_stats.json` are. To reproduce the splits, join the public labels to your own licensed copy of the corpus with `prepare_data.py`; see the Data section below.

---

I fine-tuned multilingual BERT and XLM-R on the labelled articles from my master's thesis. A TF-IDF baseline still beats both on frame accuracy, but XLM-R now has the best macro F1 on frame and the best score on stance, on both metrics. Giving the model the end of the article made it worse, not better. I re-read the articles the model got wrong, and the labels held up in 11 of 12. The gap is the model, not the labels.

## The question

My thesis, *Does the Label Matter?*, coded 762 articles from Kompas, Tempo, and The Jakarta Post, 2013 to 2024, with a codebook and LLM-assisted labelling. Each article got one frame, F1 to F5, and one stance, Supportive, Neutral, or Opposed. The thesis validated the labels by checking agreement between models: ChatGPT and Claude agreed 81% on frame and 72% on stance on a fixed 100-article set.

That answers whether LLMs agree with each other. It leaves open a different question: can those labels be learned from the text alone by a trained model? This project tests that.

## Data

The clean corpus has 785 rows. Joining it to the thesis labels gives 753 articles with both text and labels. Nine labelled articles have no text in the clean corpus, and 32 clean rows have no label.

The corpus is bilingual: English 555 (70.7%), Indonesian 230 (29.3%). The splits are fixed, seed 42, 70/15/15, stratified by frame: 527 train, 113 validation, 113 test.

Label counts on the 753: frame F1 288, F5 192, F4 143, F2 110, F3 29; stance Supportive 306, Neutral 274, Opposed 182. F3 is only 3.8% of the data, so its scores are noisy.

One important note: the codebook behind the labels is mine; an LLM applied it to the articles. A human audit checked a targeted set of high-disagreement cases, but the corpus was not independently labelled by humans, so the labels are not human gold. Every score below measures fidelity to the thesis labeller, not accuracy against human truth. Do not compare test accuracy directly with the thesis inter-model agreement numbers.

## Method

Baseline first. TF-IDF, word 1 to 2 grams, 10,000 features, balanced logistic regression, on the full text.

Then multilingual BERT, `bert-base-multilingual-cased`, as two separate single-task models, one for frame and one for stance. Learning rate 2e-5, batch size 16, 4 epochs, AdamW, class weights from the training split.

Two input versions, same 512-token budget, same model, same splits, same hyperparameters:

- Head only: the first 512 tokens of each article.
- Head plus tail: the first 255 tokens plus the last 255 tokens.

Then XLM-R, `xlm-roberta-base`, head only, as two separate single-task models. Three configs per task: A, learning rate 2e-5, 4 epochs; B, learning rate 2e-5, 6 epochs; C, learning rate 3e-5, 4 epochs. Batch size 16, max length 512, AdamW, class weights from the training split. For each task I picked the config with the best macro F1 on validation, then evaluated that config once on test. Frame picked C, validation macro F1 0.685 against 0.601 for A and 0.679 for B. Stance picked B, validation macro F1 0.574 against 0.523 for A and 0.567 for C.

The reasoning column from the thesis labels was never used as input. It is a label-justifying summary written after labelling, so it leaks the label. Splits were locked, and nothing was tuned on test data.

One correction during the work: I started with IndoBERT, then checked the corpus language, found it bilingual, and switched to multilingual BERT. The IndoBERT run was stopped and superseded.

## Results

Test set n=113, same split for every model.

| Task | Model | Accuracy | Macro F1 |
|------|-------|----------|----------|
| Frame | TF-IDF baseline | 0.699 | 0.685 |
| Frame | mBERT, head only | 0.664 | 0.655 |
| Frame | mBERT, head plus tail | 0.646 | 0.628 |
| Frame | XLM-R, config C, lr 3e-5, 4 epochs | 0.673 | 0.707 |
| Stance | TF-IDF baseline | 0.646 | 0.628 |
| Stance | mBERT, head only | 0.646 | 0.631 |
| Stance | mBERT, head plus tail | 0.628 | 0.620 |
| Stance | XLM-R, config B, lr 2e-5, 6 epochs | 0.673 | 0.642 |

![Test accuracy and macro F1 by model, frame and stance](figures/results-overview.svg)

*Test set n=113. The y-axis starts at 0.55 so the small gaps are visible; the differences between models are one to six articles.*

With multilingual BERT the transformer loses to word counting on frame in both versions, and ties it on stance in the first version, then falls slightly behind in the second. XLM-R changes the picture: it has the best macro F1 on frame, 0.707, and the best accuracy and macro F1 on stance, 0.673 and 0.642. But TF-IDF still has the best frame accuracy, 0.699 against 0.673, so the headline is mixed, not a clean win for the transformer.

Per-class F1, frame:

| Class | TF-IDF | mBERT, head only | XLM-R |
|-------|--------|------------------|-------|
| F1 | 0.737 | 0.639 | 0.620 |
| F2 | 0.714 | 0.651 | 0.718 |
| F3 | 0.750 | 0.727 | 0.889 |
| F4 | 0.444 | 0.444 | 0.522 |
| F5 | 0.781 | 0.813 | 0.787 |

Per-class F1, stance:

| Class | TF-IDF | mBERT, head only | XLM-R |
|-------|--------|------------------|-------|
| Supportive | 0.787 | 0.860 | 0.854 |
| Neutral | 0.521 | 0.500 | 0.414 |
| Opposed | 0.576 | 0.531 | 0.658 |

The transformer beats the baseline on F5 and Supportive, ties on F4, and is below it everywhere else. XLM-R improves F2 and F4 on frame and Opposed on stance, but Neutral gets worse, 0.414 against 0.500 for multilingual BERT, with 24 of 43 true Neutral articles predicted Opposed. F3 support is 4, so its 0.889 is fragile.

Per language, head only: frame, mBERT English 0.675, Indonesian 0.636; TF-IDF English 0.750, Indonesian 0.576. Stance, mBERT English 0.713, Indonesian 0.485; TF-IDF English 0.650, Indonesian 0.636. The model helps Indonesian frame and English stance, and fails badly on Indonesian stance. Indonesian test n=33 is small, so these splits are indicative, not precise.

## Why it fails

The misses are mostly boundary cases, not obvious errors. F4, governance and environmental justice, is the weakest frame class, 8 of 22 right in the multilingual BERT head-only run, spread across F1, F2, and F3. XLM-R improves it to 12 of 22, but it still confuses F4 with F1 and F2. Neutral is the weakest stance class, 19 of 43 right for multilingual BERT, with 18 predicted Opposed. XLM-R makes it worse, 12 of 43 right, with 24 predicted Opposed. The Neutral versus Opposed boundary is still the hardest part of the task.

![XLM-R frame confusion matrix, test set](figures/xlmr-frame-confusion.svg)

*XLM-R frame confusion matrix, test set n=113. Rows are true labels, columns are predictions. F4 leaks into F1 and F2; the diagonal is strongest on F5 and F2.*

Truncation is not the explanation. Head plus tail made both tasks slightly worse, and it made F4 worse still, 6 of 22 right, with 11 predicted F2. It also flipped the Neutral errors: in the head-only run they went mostly to Opposed, 18 against 6 Supportive; in the head-plus-tail run they went mostly to Supportive, 19 against 8 Opposed. The tail of an article pushes the model toward a positive reading, and the endings of governance stories sound like debt stories.

The gap between 81% and 66% is the finding that matters most. Two big LLMs prompting with the codebook agree 81% on frame, but a model trained on 527 examples only reproduces the labels 66% of the time. The labels are easier to reproduce by prompting a big model with the codebook than by learning them from text alone. Either the codebook reasoning carries information the text does not give a small model, or 527 examples is not enough.

## The re-read

Indonesian stance was the worst cell, so I re-read the 12 Indonesian Neutral test articles the model got wrong, 9 predicted Opposed and 3 predicted Supportive, and judged each against the stance codebook. The codebook judges the article's dominant evaluative direction, not isolated phrases, and process reporting on delays or negotiations can still be Neutral if it stays mainly descriptive.

The labels held up in 11 of 12. The one exception was a 2024 election piece where the second half foregrounds a cost overrun, food estate waste, and debt dependence, so the model's Opposed call is defensible there, and the article is borderline.

The pattern across the 11 is consistent. These are descriptive, process-oriented articles about delays, costs, and land acquisition. The model reads the negative surface vocabulary and calls Opposed, or reads the progress and calls Supportive, while the codebook's dominant-direction rule keeps them Neutral. The model cues on local vocabulary instead of the article's overall direction. That is a learnability gap on 527 training articles, not evidence the labels are wrong.

## What I learned

Run the simple baseline before the fancy model. On 527 training articles, a word counter still beats a transformer on frame accuracy, but a stronger transformer with a little tuning now beats it on macro F1 and on stance. The transformer wins where a category has distinctive language, like geopolitics or a supportive tone, and it still fails where the categories genuinely overlap, like Neutral against Opposed.

Small, bilingual, real-world data behaves differently by language and by task. The same model helps Indonesian frame and hurts Indonesian stance. An overall score hides that.

A negative result is a result when you can say why. The re-read is what turns "the model lost" into "the model lost because it reads local vocabulary while the labels judge overall direction, and the labels hold up on inspection."

## Limitations

Test set n=113, Indonesian n=33, so per-language numbers are indicative. The codebook is mine, but the labels were produced by an LLM applying it, not by independent human annotation. Two model families, one small tuning grid of three configs per task, selected on validation. Differences of one to six articles on a 113-article test set are not significance-tested, so the XLM-R gains are indicative, not proven. The re-read was a single reader, 12 articles, and one of them is genuinely borderline.

## What next

A sliding window instead of head plus tail, so the model sees the whole article. More training data, or human gold labels for a subset so the ceiling is measured against human judgment rather than the labeller. And interpretability work on the Neutral versus Opposed boundary, to show which words push the model across it. XLM-R was the stronger model, and it is done; a further model family would likely move the numbers by a couple of articles, not change the conclusion.

## Reproducibility

Code: `prepare_data.py`, `train.py`, `evaluate.py`, `baseline_tfidf.py` in this repo.

First, build the splits. The labels come from the thesis repo, `data/processed/coded_outputs.csv`; the texts are your own licensed copy of the corpus, which is private and not in this repo:

```bash
python3 prepare_data.py --labels <path-to-coded_outputs.csv> --texts <path-to-private-texts.csv> --out_dir data/splits
```

This writes `train.csv`, `val.csv`, `test.csv`, and `split_stats.json` into `data/splits/`, with the fixed 70/15/15 split, seed 42, stratified by frame. The split CSVs contain article text, so they stay out of the repo; only `split_stats.json` is committed.

Then train with `python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/mbert-frame`, and the same for stance. Add `--input_mode head_tail` for the head-plus-tail version. XLM-R: `python3 train.py --task frame --train_file data/splits/train.csv --val_file data/splits/val.csv --output_dir outputs/xlmr-frame-C --model_name xlm-roberta-base --lr 3e-5 --epochs 4`, and stance with `--task stance --output_dir outputs/xlmr-stance-B --epochs 6`. Evaluate with `evaluate.py` on `data/splits/test.csv`.

The figures in this README are generated from the metrics in `outputs/` with `python3 figures/make_figures.py`.

The article text in `data/` is private and not in this repo. Splits, labels, metrics, confusion matrices, and the error analysis are in `data/splits/`, `outputs/`, and `outputs/error-analysis/`.
