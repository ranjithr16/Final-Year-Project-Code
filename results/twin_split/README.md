# Why do look-alikes confuse SHAP? (fake data)

Run 2026-12-29. Rerun: `experiments/twin_split.py` (about 5 minutes). Settings: `config.yaml`.

## Idea

A and D are look-alikes. If SHAP splits credit between them differently on every retrain, both look like they changed when nothing did. Their total should stay steady.

## 1. Nothing broken: how much does the score wobble between retrains?

| SHAP | Correlation | A alone | A + D |
|---|---|---|---|
| Easy | 0 | 0.031 | 0.046 |
| Easy | 0.9 | **0.139** | 0.051 |
| Stock-like | 0 | 0.017 | 0.019 |
| Stock-like | 0.9 | **0.038** | 0.018 |

At 0.9, when A goes up D goes down almost exactly as much (correlation about -0.9). NICE's twins wobble more too, but it grows less.

## 2. B broken: does scoring the twins as one feature help?

| B came first, 0.9 look-alike | Apart | Together | Gain (95% range) |
|---|---|---|---|
| SHAP, easy | 85% | 99% | 14.2 (8.3 to 21.7) |
| SHAP, stock-like | 60% | 80% | 20.0 (14.2 to 25.8) |
| NICE, easy | 95% | 97% | 1.7 (0.0 to 5.0) |
| NICE, stock-like | 59% | 71% | 11.7 (5.8 to 18.3) |

## Limits

- Scoring them together means you can't tell which twin broke.
- Only B breaks here. Every feature, and DiCE, is in `results/which_feature/README.md`: SHAP gains 16 to 19 points at 0.9, NICE about nothing.
- One fewer feature to choose from makes the task slightly easier. With no look-alike, joining them gained nothing, so that isn't what drives the gain.
- We knew which features were twins. On real data you'd have to pick the groups first.
- Thought of after seeing the main results, so confirm on stock features.

## Files

`wobble.csv`, `found_B.csv` (all correlations and both methods)
