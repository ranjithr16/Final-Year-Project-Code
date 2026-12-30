# Which feature broke? (fake data, every feature in turn)

**Corrected 2026-12-29.** DiCE's own random seed gives every feature the same random numbers, so it could only try moving features all up or all down together. We now set the seed outside DiCE (`src/explain/dice_cf.py`) and reran everything. DiCE went from 65% to 68% overall. SHAP, NICE and PFI came out identical to the first run.

Run 2026-12-29. Main test: 120 repeats (30 for each of 4 setups), 17 breaks each. Then another 120 with weaker look-alikes. Rerun: `experiments/which_feature.py` (hours, skips finished repeats), then `experiments/which_feature_analysis.py` (seconds). Settings: `config.yaml`.

## Why

The scoring check only ever broke A, and three features counted equally. Methods also lean towards picking features that matter. So here every feature breaks in turn, with different strengths, and each counts equally in the score.

## Setup (ADEMP)

- **Aim:** which method finds the broken feature, and does it depend on which feature, how badly, how noisy, and look-alikes?
- **Data:** 5 features with weights A 1, B 0.6, C 0.3, D 0.6, E 0. One changes at a time: weight x 0.5, 0, -0.5 or -1. E instead starts to matter (0 to 0.6). Setups: easy (2,000 rows, noise 1) and stock-like (14,000 rows, noise 12.1), each with and without D being a look-alike of A (correlation 0.9)
- **Estimand:** which feature's weight changed
- **Methods:** DiCE, NICE, SHAP, PFI, with the scoring locked in beforehand. Same 200 stocks for every model
- **Performance:** broken feature first (main), top two, average place, break vs none. 95% BCa ranges over the 30 repeats, corrected for three comparisons where shown

## Results

| Broken feature came first | DiCE | NICE | SHAP | PFI |
|---|---|---|---|---|
| Overall | 68% | 74% | 74% | 40% |
| Easy | 86% | 93% | **98%** | 67% |
| Stock-like | 69% | 64% | **76%** | 24% |
| Easy, look-alike | 68% | **82%** | 70% | 48% |
| Stock-like, look-alike | 48% | **58%** | 52% | 22% |

| Gap in points | Gap | 95% range | Corrected range |
|---|---|---|---|
| SHAP - NICE, no look-alike | 8.5 | 5.6 to 12.0 | 5.0 to 12.9 |
| SHAP - NICE, look-alike | -9.0 | -13.4 to -5.5 | -14.4 to -4.8 |
| **How much the look-alike moves SHAP - NICE** | **-17.6** | -24.6 to -11.9 | -26.5 to -10.8 |
| SHAP - NICE, stock-like with look-alike only | -5.5 | -11.2 to -0.8 | -12.6 to 0.3 |
| NICE - DiCE, no look-alike | 0.6 | -2.8 to 4.3 | -3.5 to 5.0 |
| NICE - DiCE, look-alike | 11.5 | 7.6 to 15.7 | 6.8 to 16.7 |
| NICE - DiCE, overall | 6.0 | 4.0 to 8.5 | 3.5 to 9.2 |
| SHAP - DiCE, overall | 5.8 | 3.4 to 8.3 | 2.8 to 8.8 |
| SHAP - NICE, overall | -0.2 | -1.9 to 1.5 | -2.3 to 1.9 |

| By break size | DiCE | NICE | SHAP | PFI |
|---|---|---|---|---|
| Half as strong | 46% | 53% | 60% | 43% |
| Stops mattering | 65% | 71% | 74% | 51% |
| Half flip | 77% | 82% | 79% | 45% |
| Full flip | 82% | 88% | 84% | 26% |
| Useless feature starts to matter | 70% | 76% | 71% | 37% |

Break vs none (0.5 = guessing, 1 = perfect), no ranges worked out:

| | DiCE | NICE | SHAP | PFI |
|---|---|---|---|---|
| Easy | 0.92 | 0.95 | 0.98 | 0.85 |
| Stock-like | 0.74 | 0.74 | 0.82 | 0.47 |
| Easy, look-alike | 0.72 | 0.84 | 0.80 | 0.65 |
| Stock-like, look-alike | 0.62 | 0.71 | 0.72 | 0.49 |

## Weaker look-alikes

Added after the main test, same breaks and scoring. The 0 and 0.9 columns are the main test's runs.

| Broken feature came first | 0 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| DiCE | 78% | 74% | 72% | 58% |
| NICE | 78% | 77% | 75% | **70%** |
| SHAP | **87%** | **83%** | **80%** | 61% |
| PFI | 45% | 46% | 47% | 35% |

| SHAP - NICE, points (95% range) | 0 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| Both noise levels | 8.5 (5.6 to 12.0) | 6.5 (3.7 to 9.8) | 5.0 (1.6 to 8.6) | -9.0 (-13.4 to -5.5) |
| Easy | 4.8 (2.5 to 7.1) | 4.7 (2.3 to 6.9) | 5.8 (3.5 to 8.0) | -12.6 (-18.5 to -7.9) |
| Stock-like | 12.3 (7.2 to 18.6) | 8.3 (3.2 to 13.7) | 4.2 (-1.6 to 10.6) | -5.5 (-11.2 to -0.8) |

- **NICE only takes the lead somewhere between 0.7 and 0.9.** We didn't test in between, so we can't say where.
- On easy data it's a sudden drop, not a slope. With stock-like noise it looks more gradual. So don't quote the "per 0.1 more alike" rows in `lookalike_gaps.csv` as if the change were steady.
- These ranges are not corrected for looking at several strengths.

## Scoring the look-alikes as one feature

A and D's changes are added together and count as one feature. If A or D broke, naming the pair is right. "Apart" is marked the same way (naming either twin counts), so the two are comparable. That's why "apart" is higher here than in the tables above.

| 0.9 look-alike, every feature broken in turn | Apart | Together | Gain (95% range) |
|---|---|---|---|
| SHAP, easy | 78% | **96%** | 18.8 (13.7 to 24.8) |
| SHAP, stock-like | 63% | **78%** | 15.8 (11.5 to 20.3) |
| NICE, easy | 85% | 86% | 1.4 (-1.2 to 4.1) |
| NICE, stock-like | 66% | 66% | 0.2 (-2.6 to 3.1) |
| DiCE, easy | 76% | 80% | 4.6 (0.2 to 10.2) |
| DiCE, stock-like | 58% | 66% | 7.9 (3.7 to 13.0) |

| SHAP together - NICE apart (its usual scoring) | 0 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| Easy | 3.2 (0.6 to 5.8) | 5.3 (2.5 to 8.0) | 6.8 (4.3 to 9.0) | 11.9 (9.0 to 15.7) |
| Stock-like | 9.5 (3.7 to 16.2) | 13.0 (8.1 to 18.4) | 14.2 (8.9 to 19.0) | 12.3 (6.6 to 17.2) |

- **With this fix SHAP leads NICE at every look-alike strength.**
- NICE gains when an unrelated feature breaks, but loses about as much when a twin does. Every feature is in `twins_together.csv`.
- **The cost:** you know one of the pair broke, not which.
- Joining A and D when they aren't alike gains nothing and costs a point or two, so only join real look-alikes.
- Thought of after seeing the results, and not corrected for several comparisons. Confirm on stock features.

## What we took from it

- **Look-alikes decide who leads.** SHAP is ahead without one, NICE with a very close one. Scoring the look-alikes as one feature puts SHAP back ahead.
- **It isn't only the look-alikes that suffer.** With a look-alike, SHAP drops from 91% to 71% on B, which has nothing to do with A or D. When it misses B it nearly always blames A or D. Why: SHAP splits credit between the twins, and the split moves around with every retrain. Tested in `results/twin_split/`.
- **SHAP still leads when the look-alike pair's main feature (A) breaks** (91% against NICE's 84%). That's why the scoring check, which only broke A, didn't show this.
- **Fading vs flipping still holds:** SHAP does better on weakened features, NICE on full flips. The SHAP - NICE gap moves by 11.3 points between them (6.2 to 16.5).
- **Does borrowing from real rows help (NICE vs DiCE)?** Only clearly when there's a close look-alike (11.5 points). Without one we can't separate them (0.6, range -2.8 to 4.3).
- **The weak feature (C) under stock-like noise is close to guessing for everyone** (roughly 22 to 38%, PFI lower).

## Limits

- The look-alike and fading vs flipping comparisons in `gaps.csv` were added after seeing the results. The look-alike question was in the brief beforehand, but confirm it on stock features.
- The overall number depends on the mix of setups. Half have a look-alike, so don't quote 74 vs 74 without the breakdown.
- One look-alike pair, always A and D. Nothing tested between 0.7 and 0.9, or above.
- The scoring was chosen on A breaks. It was not re-picked here.
- Fake data, additive rule, one model type.

## Files

`scores.csv`, `gaps.csv`, `by_break.csv` (every cell), `break_vs_none.csv`, `blamed.csv`, `picked_when_nothing_broke.csv`, `found.png`, `lookalike_strength.csv`, `lookalike_gaps.csv`, `lookalike_strength.png`, `twins_together.csv`, `twins_together_gaps.csv`. Per-repeat numbers are in `data/which_feature/` (not on GitHub).
