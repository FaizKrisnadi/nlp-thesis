# Truncation test plan, next step after error analysis (2026-11-06)

Baseline to beat, same test split n=113, seed 42:
- Frame: TF-IDF 0.699 accuracy / 0.685 macro F1; mBERT first-512 0.664 / 0.655
- Stance: TF-IDF 0.646 / 0.628; mBERT first-512 0.646 / 0.631

Current `train.py` truncates with the tokenizer (`truncation=True, max_length=512`),
so it keeps only the first 512 tokens. There is no separate title column in
`data/texts.csv` (fields: `document_id`, `full_text`); the lead is the start
of `full_text`. Do not claim a title field exists.

## Test 1, head plus tail (cheap, run first)

Input: first 256 tokens + last 256 tokens, concatenated, total 512.
Rationale: news conclusions and stance cues often sit at the end; this tests
whether the tail carries signal the first-512 run missed, without new code
for chunking.
Run frame and stance separately, same hyperparameters (lr 2e-5, 4 epochs,
batch 16), same splits, tune on validation, report test once.
Compare per-language (EN n=80, ID n=33) and per-class, especially F4 and Neutral.

## Test 2, sliding window (only if Test 1 helps, or if head-plus-tail is flat but long-article errors persist)

Split each article into 512-token chunks with 128-token overlap, run the
trained classifier per chunk, aggregate by mean logit (primary) and majority
vote (secondary, report both). This needs new evaluation code; do not retrain
per chunk unless the aggregation result justifies it.

## Do not do yet

- No new model (XLM-R) and no hyperparameter sweep until truncation is
  settled, otherwise the truncation effect cannot be isolated.
- No training on test data, no tuning on test data.

## Parallel human check, no GPU needed

Indonesian Neutral test articles, n=18, mBERT correct 6, predicted Opposed 9,
Supportive 3. Re-read these 18 (IDs in `mbert_stance_joined.csv`, filter
`langdetect_lang=id` and `true_label=Neutral`) and judge: is the Neutral label
plausible, or is Opposed defensible? That settles whether the worst cell
(Indonesian stance accuracy 0.485) is label noise or a model gap.
Use the joined CSV as the authoritative ID list: filter
`mbert_stance_joined.csv` to `langdetect_lang=id` and `true_label=Neutral`.
Count checked 2026-11-06: n=18, correct 6, predicted Opposed 9, Supportive 3.
