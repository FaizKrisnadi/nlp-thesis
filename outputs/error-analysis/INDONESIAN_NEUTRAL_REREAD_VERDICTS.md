# Indonesian Neutral re-read: verdicts

Re-read done 2026-11-07, about 01:00 WIB, by Muse, for Faiz to inspect.
Source: `INDONESIAN_NEUTRAL_REREAD_PACK.md` in this same folder (full text of all 12 articles).
Judged against the thesis stance codebook (`codebook/stance_codebook.md` in the thesis repo):
Supportive is a positive overall evaluation or primary emphasis on benefits, defenses, or achievements;
Neutral is mainly descriptive, balanced, process-oriented, or explicitly non-committal;
Opposed is a negative overall evaluation or primary emphasis on risks, criticism, failures, or harmful consequences.
Coding rule: use the article's dominant evaluative direction, not isolated phrases. Process reporting on
delays, negotiations, or administrative hurdles can still be Neutral if mainly descriptive. Opposed only
when criticism, failure, or risk is clearly foregrounded as the main evaluative thrust.
Labels are from the thesis labeller, not human gold labels. These verdicts are Muse's first pass, not
Faiz's own verdict; he asked to inspect them.

## Verdict table

| # | document_id | mBERT predicted | Words | Verdict | One-line reason |
|---|----------------|-----------------|-------|---------|-----------------|
| 1 | JKPOST0020160130ec1u0002v | Opposed | 394 | Neutral holds (borderline) | Interview Q&A, descriptive process reporting; lead is negative-tinged but both ministers are presented, no criticism foregrounded |
| 2 | JKPOST0020171114edbf00017 | Opposed | 625 | Neutral holds | Land-delay report balanced by progress figures and officials' positive framing; descriptive |
| 3 | JKPOST0020230411ej4b00005 | Opposed | 1007 | Opposed defensible (borderline) | Second half foregrounds cost overrun, food-estate waste, and debt dependence as the main thrust; first half is balanced |
| 4 | KOMPID0020231018ejai005mt | Opposed | 1008 | Neutral holds | Balanced consumer comparison of Whoosh vs Argo Parahyangan, mixed views, ends with improvement suggestions |
| 5 | TEMPID0020160104ec15000s0 | Opposed | 351 | Neutral holds | Capital-deposit progress report, 68 percent paid, target date given; descriptive |
| 6 | TEMPID0020160623ec6o0008e | Opposed | 451 | Neutral holds (borderline) | CDB loan not yet disbursed, but the article is descriptive process reporting with no editorialising; closest alternative is Opposed |
| 7 | TEMPID0020170131ed210005l | Opposed | 424 | Neutral holds | Land-acquisition status report, 90 percent done, figures and official quotes; descriptive |
| 8 | TEMPOE0020170320ed3k0002t | Opposed | 631 | Neutral holds | Bridge-funding options reported alongside official confidence; balanced and process-oriented |
| 9 | TEMPOE0020170514ed5e000gp | Opposed | 516 | Neutral holds | Main news is the loan signing finally happening; cost overrun is a secondary caveat |
| 10 | JKPOST0020161014ecae0000i | Supportive | 700 | Neutral holds | Balanced two-year infrastructure report; obstacles and opposition criticism get real space |
| 11 | JKPOST0020231107ejb700003 | Supportive | 1291 | Neutral holds | Analytical essay, logistics costs down but LPI rank fell and constraints flagged; balanced |
| 12 | TEMPID0020231019ejaj0002w | Supportive | 1095 | Neutral holds | Balanced BRI analysis; debt-trap risks, censorship, and misinformation concerns get substantial space |

## Summary

- Neutral holds: 11 of 12.
- Opposed defensible: 1 of 12 (article 3, borderline).
- Supportive defensible: 0 of 3 predicted Supportive.

## What this settles

The labels hold. The Indonesian stance weak spot is a model gap, not label noise.
The pattern across the 11 is consistent: these are descriptive, process-oriented articles about delays,
costs, and land acquisition, and the model reads the negative surface vocabulary (delay, cost overrun,
land problems) and calls Opposed, or reads progress and benefits and calls Supportive. The codebook's
dominant-direction rule keeps them Neutral, because criticism or benefit is not foregrounded as the
article's main evaluative thrust. The model is cueing on local vocabulary rather than the article's
overall evaluative direction. That is a learnability gap on 527 training articles, not evidence the
labels are wrong.

Caveats: this is one reader (Muse), not an independent human audit, and n=12 is small. Article 3 is
genuinely borderline and could reasonably go either way. Article 6 is the next closest to Opposed.
Faiz's own inspection is the check that matters; if he disagrees on any article, his verdict replaces
this one.
