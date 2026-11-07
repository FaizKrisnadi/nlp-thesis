# Error analysis: mBERT vs TF-IDF, test n=113

Run 2026-11-06 in this VM, from `outputs/mbert-frame/eval/predictions.csv`,
`outputs/mbert-stance/eval/predictions.csv`, TF-IDF predictions re-run in
this VM with the same method as `baseline_tfidf.py`, joined to
`data/language.csv` (langdetect) and `data/splits/test.csv`.
Test set: English 80, Indonesian 33. Indonesian n=33 is small, so a
difference of a few articles is several points. Treat per-language
differences as indicative, not precise.

## Per-language accuracy and macro F1

| model | task | EN acc | EN macro F1 | ID acc | ID macro F1 |
|---|---|---|---|---|---|
| TF-IDF | frame | 0.750 | 0.691 | 0.576 | 0.479 |
| mBERT | frame | 0.675 | 0.584 | 0.636 | 0.655 |
| TF-IDF | stance | 0.650 | 0.576 | 0.636 | 0.617 |
| mBERT | stance | 0.713 | 0.664 | 0.485 | 0.527 |

Frame: mBERT wins on Indonesian, loses on English. Stance: mBERT wins on
English, loses badly on Indonesian. TF-IDF is more balanced across
languages on stance, and much stronger on English frame.

## Length

Words per article, correct vs incorrect median:

- mBERT frame: correct 625, incorrect 659. Over 600 words 0.635 correct,
  600 or under 0.700.
- mBERT stance: correct 601, incorrect 804. Over 600 words 0.587,
  600 or under 0.720.
- TF-IDF frame: over 600 words 0.619, 600 or under 0.800.
- TF-IDF stance: over 600 words 0.587, 600 or under 0.720, identical
  to mBERT on stance.

Long articles are harder for both models, not only for mBERT. That
weakens a truncation-only explanation for mBERT losing on frame, since
TF-IDF, which sees the full text, drops even more on long frame articles.
Truncation is still worth testing, but it is not the whole story.

## What the misses look like

Frame, true F4, 14 of 22 missed. Examples, all plausible boundary cases:
- Koran Tempo, Indonesian, 984 words, high-speed rail subsidy editorial,
  true F4, predicted F2.
- Tempo.co, English, nickel smelter furnace explosion, Walhi urging a stop,
  true F4, predicted F3.
- Jakarta Post, English, high-speed train on track, true F4, predicted F2.
- Koran Tempo, Indonesian, energy transition opinion, true F4,
  predicted F1.

Stance, true Neutral, 24 of 43 missed. Examples:
- Jakarta Post, English, Batang industrial park commentary, "could just be
  hot air", true Neutral, predicted Supportive.
- Koran Tempo, Indonesian, 2024 election piece, true Neutral,
  predicted Opposed.
- Jakarta Post, English, high-speed rail costs swelling, true Neutral,
  predicted Opposed.
- Koran Tempo, Indonesian, CDB loan not yet disbursed, true Neutral,
  predicted Opposed.

These are not obvious model errors. F4 overlaps F2, F3, and F1, and
Neutral overlaps Opposed when the article reports a cost overrun, a
delay, or a criticism. That matches the thesis warning that stance is
not a precise stand-alone measure.

## What this means for next steps

1. The main split is language by task, not length alone: mBERT stance
   on Indonesian is the worst cell, 0.485 accuracy on n=33.
2. Test truncation next, title plus lead or a sliding window, but do not
   expect it to explain the whole frame gap, since TF-IDF also drops
   on long articles.
3. Check Indonesian stance labels specifically: are they noisier, or
   does mBERT need more Indonesian stance training data? A small
   human re-read of the Indonesian Neutral test articles would settle
   whether the labels or the model are at fault.
4. Do not retrain on test data, and do not tune on test. Any new run
   tunes on validation and reports test once.
