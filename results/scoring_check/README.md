# Scoring check: how should we score DiCE, NICE and SHAP?

Run 28 to 29 December 2026, on fake data only. 360 experiments, about 4.5 hours, no failures.

**Rerun 30 December with a DiCE bug fixed** (see `results/which_feature/README.md`). All numbers here are from the rerun. SHAP, NICE and PFI came out identical. DiCE went from 72.6% to 73.8%, and its best scoring is still direction.

## Question

Each method says what changed between the old and new model in its own way. How do we turn that into one number per feature, so we can fairly ask which method finds the broken one?

## Short answer

| Method | Best scoring | Picks the broken feature |
|---|---|---|
| SHAP | normal amounts, averaged over the stocks | 78% |
| NICE | direction only, averaged over the stocks | 74% |
| DiCE | direction only, averaged over the stocks | 74% |
| PFI (extra baseline) | change in importance | 51% |

Guessing gets 20%, but A gets picked 25 to 33% of the time even when nothing broke (see "Fairness checks"). Dividing by each method's usual wobble ("surprise") made all of these worse.

## Setup

In ADEMP form (Morris et al. 2019, the usual layout for simulation studies):
- **Aims:** choose a fair scoring, then compare DiCE, NICE and SHAP
- **Data:** the fake data below, 12 setups and 5 break sizes
- **Estimand:** which feature's effect changed (always A)
- **Methods:** DiCE, NICE, SHAP and PFI
- **Performance measures:** A first (main), average place, break vs none

Details:
- 5 features, A to E. A stock is a winner if A + B + C plus noise is above the median. D and E do nothing, unless D is a look-alike of A (below).
- The break is one dial, A's weight: 1 (nothing broken), 0.5, 0, -0.5, -1 (full flip). **A is always the broken feature.**
- 12 setups, 30 repeats each:
  - look-alikes: none / D is a useless copy of A (correlation 0.9) / D is a copy that also matters
  - 14,000 rows at noise 1.0 (easy), 12.1 (roughly like stocks), 24.4 (worse), plus 5,000 rows at 12.1
- Each repeat trains 1 old model, 5 new ones (one per break size) and 6 refits on reshuffled old data.
- DiCE, NICE and SHAP explain the same 300 stocks. PFI uses 4,000 separate rows.
- XGBoost: 100 trees, depth 5, learning rate 0.01. DiCE uses `random` mode, NICE uses `sparsity`.
- Check: every NICE counterfactual flipped the prediction, and all but one of DiCE's 1.3 million, changing about 1.5 (NICE) and 1.6 (DiCE) features on average.

## Scorings tried

"Winner" below means the model predicts the top half.

| Name in the csv | SHAP | NICE and DiCE |
|---|---|---|
| direction | does this value push towards winner, + or - | was it raised or lowered to get a winner, + or - |
| amount / distance | the SHAP value, signed | how far the feature moved, signed |
| share | share of the total credit, signed | share of the CounterShapley credit, signed |
| credit | | CounterShapley: how much of the push came from this feature |
| size only / used | size of the SHAP value, no direction | was the feature changed at all, no direction |

Each was compared two ways: **average** (average over the stocks, then old vs new) and **per stock** (old vs new for each stock, then average).

**Surprise** = change / how much it usually changes when nothing broke. "Usual" came from either:
- **no-break runs:** only possible on fake data (also tried as a z-score)
- **bootstrap refits:** retrain on reshuffled old data, would also work on real stocks

**How we judge a scoring:**
- **A first (main metric):** how often A had the biggest change. Ties share the point.
- **Top two and average place:** give credit for near misses. Average place: 1 is best, guessing gets 3.
- **Break vs none:** can it tell a broken run from an unbroken one? 0.5 = guessing, 1 = perfect.

We only compare ranks inside each method, so the units never need to match.

## Results

### By break size (best simple scoring)

| | SHAP | NICE | DiCE | PFI |
|---|---|---|---|---|
| Full flip (-1) | 86% | 86% | 83% | 36% |
| Half flip (-0.5) | 86% | 82% | 80% | 56% |
| Stops mattering (0) | 80% | 72% | 76% | 57% |
| Half as strong (0.5) | 61% | 56% | 56% | 56% |

### By look-alikes

| | SHAP | NICE | DiCE | PFI |
|---|---|---|---|---|
| None | 89% | 86% | 86% | 51% |
| Useless copy of A | 76% | 71% | 71% | 47% |
| Copy that also matters | 70% | 66% | 65% | 55% |

### Other ways of looking at it

| | A first | Top two | Average place | Break vs none |
|---|---|---|---|---|
| SHAP | 78% | 90% | 1.40 | 0.85 |
| NICE | 74% | 84% | 1.53 | 0.85 |
| DiCE | 74% | 85% | 1.53 | 0.85 |
| PFI | 51% | 72% | 2.01 | 0.64 |
| Guessing | 20% | 40% | 3 | 0.5 |

- **Near misses:** when wrong, A is second 55% of the time for SHAP, 43% DiCE, 41% NICE. But A's change is typically only 54 to 60% of the winner's, so these are often clear misses.
- **Setup by setup:** out of 48 setup and break size combinations, SHAP is best alone in 20, DiCE in 4, NICE in 3, and 21 are tied (these three only).
- **Break vs none:** the three are level overall. By break size it's about 0.96 for a full flip but only 0.69 to 0.72 when A is half as strong. Using A's own change instead of the biggest one gives nearly the same (`break_vs_none.csv`).

### Fairness checks

**Who gets picked when nothing broke?** If a method leans towards A anyway, its score is flattered.

| Picks A when nothing broke | SHAP | NICE | DiCE | PFI |
|---|---|---|---|---|
| No look-alike | 28% | 32% | 24% | 37% |
| Useless copy | 28% | 25% | 22% | 29% |
| Copy that also matters | 41% | 35% | 28% | 32% |
| Average | 32% | 31% | 25% | 33% |

Features that matter wobble more, so they get picked more. The honest floor is about 25 to 33%, not 20%. SHAP and NICE lean about the same, so it doesn't explain SHAP's lead over NICE. DiCE leans less, so its gap to SHAP may be slightly flattered. Breaking a feature other than A would test this properly.

**Who gets blamed when wrong?** With a look-alike that also matters, SHAP blames the look-alike 87% of the time (DiCE 65%, NICE 55%). So SHAP mostly lands on the wrong twin, while the others' mistakes are more spread out. Full table in `blamed.csv`.

### Gaps

BCa bootstrap over the 30 repeats, 30,000 resamples. The corrected range allows for making three comparisons (Bonferroni). All of them by break size are in `gaps.csv`.

| | Gap | 95% range | Corrected range |
|---|---|---|---|
| SHAP - NICE | 4.2 points | 1.1 to 7.1 | 0.4 to 7.7 |
| SHAP - DiCE | 4.4 points | 1.7 to 7.0 | 1.1 to 7.6 |
| NICE - DiCE | 0.2 points | -2.5 to 2.9 | -3.1 to 3.4 |
| SHAP - NICE, full flips only | 0.3 points | -3.1 to 3.6 | -3.9 to 4.4 |
| SHAP - DiCE, full flips only | 2.9 points | -0.3 to 7.2 | -0.8 to 8.3 |
| SHAP - NICE, A stops mattering | 7.9 points | 3.6 to 12.5 | 2.8 to 13.5 |
| SHAP - DiCE, A stops mattering | 4.3 points | -0.3 to 9.0 | -1.1 to 10.0 |

- **Is SHAP's lead really bigger when A fades?** Tested directly (lead when A stops mattering minus lead on a full flip): 7.6 points over NICE (95% range 4.4 to 10.4), so yes. Over DiCE it's 1.4 (-3.9 to 6.4), so we can't say. The run before the DiCE fix did suggest it for DiCE too, so don't quote that. Part of NICE's gap could be a ceiling, since everyone scores near 100% on easy full flips.
- **"Tied" means we can't tell them apart, not that they're equal.** On full flips SHAP and NICE could still be 3 or 4 points apart either way.
- **Average place:** SHAP is 0.13 places better than both NICE and DiCE (95% ranges about 0.07 to 0.19, percentile bootstrap, side script).
- **Enough repeats?** To have about an 80% chance of spotting a true 5 point gap takes roughly 18 to 24 repeats overall, but up to about 70 for a single break size. So 30 is enough overall and thin for the breakdowns.

### Scoring versions (averaged over the stocks)

| | No surprise | Surprise, no-break runs | Surprise, bootstrap refits |
|---|---|---|---|
| SHAP amount | **78%** | 60% | 59% |
| SHAP direction | 60% | 69% | 65% |
| SHAP share | 31% | 17% | 22% |
| SHAP size only | 61% | 38% | 44% |
| NICE direction | **74%** | 64% | 61% |
| NICE share | 66% | 53% | 47% |
| NICE credit | 64% | 52% | 54% |
| NICE distance | 63% | 59% | 55% |
| NICE used | 50% | 41% | 40% |
| DiCE direction | **74%** | 63% | 58% |
| DiCE distance | 72% | 63% | 57% |
| DiCE share | 72% | 55% | 53% |
| DiCE credit | 66% | 52% | 49% |
| DiCE used | 45% | 34% | 31% |
| PFI | **51%** | 34% | 38% |

Per stock was much worse for NICE and DiCE (best 41% and 38%). The exception is SHAP direction, per stock, with surprise: 74% with no-break runs, 68% with bootstrap refits, 50% without.

**Guarding against luck:** we tried 116 versions in total (32 SHAP, 40 NICE, 40 DiCE, 4 PFI), all in `all_versions.csv`. With this many, one can look best by chance. So the scoring was chosen on half the repeats and tested on the other half. Both halves chose the same one for each method, and it held up: SHAP 78%, NICE 74%, DiCE 74%, PFI 51%.

## What we took from it

- **The scoring changes the winner.** On direction only, SHAP gets 60% and loses to both. Give each method its best scoring and report the others.
- **Why SHAP needs amounts (our explanation, not tested):** it gives every feature a plus or minus, even useless ones, so direction alone hides fading and adds noise. NICE and DiCE only change 1 or 2 features, so being picked already says it matters.
- **Why surprise backfires (not tested):** useless features barely wobble, so tiny random changes in them look huge.
- **PFI misses flips** because it has no direction.
- **CounterShapley isn't needed** for the main score.
- **Likely story:** we can't separate counterfactuals from SHAP when a pattern reverses. When it fades, NICE falls behind SHAP. DiCE might too, but we can't say.

## Locked in

- Scoring: SHAP amounts, NICE and DiCE direction, averaged over the stocks, no surprise.
- Metrics: A first (main), average place, break vs none. Always show the breakdown by break size and SHAP on direction only (60%, top two 77%, average place 1.82).
- Ranges: BCa bootstrap, 30,000 resamples, corrected when comparing all three. Give the gap and its range, never "significant" or "no difference".
- Chosen here, on fake data, before touching stocks. Don't change it later because of who wins.

## Limits

- **Followed up:** this only ever broke A. Breaking every feature changed the picture for NICE vs DiCE and for look-alikes, see `results/which_feature/README.md`.
- The overall number averages easy and hard setups equally. A different mix would move it, so quote it with the breakdown.

- The ranges only cover luck between repeats of this fake data, not whether it carries over to real stocks.
- Fake data, simple additive rule, one model type, and A is always the one that breaks.
- 30 repeats per setup, so single cells in `by_setup.csv` are rough. Trust the averages more.
- "Break vs none" in `all_versions.csv` is how well the biggest change separates a break from no break (0.5 = guessing, 1 = perfect). The best versions of all three get about 0.85, so a break is not always obvious.
- Says nothing yet about who wins on real stock features.

## Earlier, smaller tests

These led to this run. It replaces them, so don't quote their numbers.
- 16 to 24 repeats: all three find a full flip, and more training data helps more than more stocks (Set 5 in the notes).
- 24 to 60 repeats, no look-alikes: first sign that direction only hurts SHAP.

## Papers we looked at

- CounterShapley, arXiv 2306.06506: splits a counterfactual's effect between the features it changed. Used for "credit" and "share".
- Albini et al. 2023, arXiv 2307.06941: warns about just counting changed features.
- FLEX 2025, arXiv 2511.11891: how often features change, no direction.
- Mothilal et al. 2021, arXiv 2011.04917: counterfactuals and SHAP often disagree (only read a summary).
- Keane, Kenny, Delaney and Smyth 2021, arXiv 2103.01035: how to judge if a counterfactual is good. Source for a possible side table: distance, number of features changed, how unlike real data it is.
- A quick search found nobody comparing old and new models this way. Not a proper literature search.

## Statistics references

- DiCiccio and Efron 1996, Bootstrap confidence intervals (BCa).
- Hesterberg 2011, Bootstrap (use far more than 1,000 resamples: about 30,000 for BCa).
- Amrhein, Greenland and McShane 2019, Retire statistical significance (a range including zero doesn't mean no difference).
- Wasserstein and Lazar 2016, ASA statement on p-values (say how many analyses you ran).
- Morris, White and Crowther 2019, ADEMP (recommended in the P6 slides, not read yet).

## Files

- `all_versions.csv`: every scoring version. `by_setup.csv`: the chosen versions for every setup and break size. `blamed.csv`: who gets picked when wrong, and when nothing broke. `gaps.csv`: gaps between methods with ranges. `break_vs_none.csv`: telling a break from no break. `config.yaml`: settings used.
- `data/scoring_check/`: raw results, 360 files, 78 MB. **Local only, not on GitHub.**

To redo it (the first command skips anything already in `data/scoring_check/`):

```bash
OMP_NUM_THREADS=1 .venv/bin/python experiments/scoring_check.py
.venv/bin/python experiments/scoring_check_analysis.py
```
