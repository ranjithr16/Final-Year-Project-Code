# Localising Broken Relationships in Stock-Return Models with Instance-Based Counterfactuals

Final-year project. When a stock-return classifier is refit after a regime change, which method best identifies the feature-return relationship that broke: computed counterfactuals (DiCE), instance-based counterfactuals (NICE) or SHAP difference?

> 🚧 Work in progress.

## Overview

A gradient-boosted classifier (XGBoost) predicts each month whether each stock will beat the cross-sectional median return the next month. When the market changes regime, a feature-return relationship can break, for example when momentum stops working.

The diagnosis pipeline:
1. Train an **old model** on window A and a **refit model** on a recent window B.
2. Generate counterfactuals for the same query stocks under both models, in two ways: **computed** (DiCE) and **instance-based** (NICE, which borrows values from the nearest unlike neighbour).
3. Score each feature by how differently it is used in the two sets of counterfactuals.
4. For each method, the top-ranked feature is its predicted broken relationship.

The method is evaluated on a **planted-break benchmark**: real price and volume features with labels generated from a known rule that changes on a known date, so the broken feature is known. DiCE and NICE are compared with each other and against:
- SHAP difference, the main competitor
- permutation-importance difference, as an extra baseline
- logistic-regression coefficient change, as a sanity check
- a random ranking

## Repository structure

```
configs/      experiment configs (yaml)
data/         raw and processed data (not tracked)
src/
  data/       download, feature construction, labels
  benchmark/  planted-break rules
  models/     XGBoost + logistic regression, purged time splits
  explain/    DiCE, NICE, SHAP-difference, PFI-difference
  eval/       localisation metrics and null test
experiments/  one script per experiment
results/      tables and figures
tests/        leakage and unit tests
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core dependencies: `xgboost`, `scikit-learn`, `NICEx`, `dice-ml`, `shap`, `pandas`, `matplotlib`, `pyarrow`, `yfinance`.

## Data

All main-benchmark data is free:
- **Prices and volume:** `yfinance` (Stooq as a fallback), current S&P 500 members, 2005 onwards.
- **Factor returns:** Kenneth French Data Library, for sanity-checking momentum.
- **Market series:** FRED (rates) and CBOE (VIX).

Downloaded data goes in `data/raw/` and processed monthly feature panels in `data/processed/` as parquet, untracked in git.

## Running experiments

Each experiment is driven by a config file and writes its config alongside its results:

```bash
python experiments/<experiment>.py --config configs/<experiment>.yaml
```

## Results

> This section lists the planned evaluation.

### Metrics
- **Top-1 localisation accuracy:** how often the true broken feature ranks first.
- **Mean rank** of the true broken feature.
- **Who gets blamed:** which feature is picked when the answer is wrong, and when nothing broke.
- **Null-test separation:** AUROC of disagreement scores with a planted break against two refits with no break. A method is only useful if a real break stands out clearly from ordinary refit noise.

Each configuration is repeated across seeds and windows, and reported as a mean with a 95% confidence interval.

### Benchmark conditions
| Axis | Values | Question it answers |
|---|---|---|
| Broken feature | each feature, including correlated pairs (e.g. Mom12m vs Mom6m) | Does a method smear credit across correlated features? |
| Break type | zero coefficient, sign flip, interaction change | Which kinds of break can each method detect? |
| Break size | small, large | How sensitive is each method? |
| Break shape | abrupt, gradual | Does a slow drift still get localised? |
| Noise level | benchmark R² from ~0.5% to ~5% | Where does each method stop working? |
| Refit window | short to long (default: 4 years) | How much recent data does diagnosis need? |

### Planned figures
1. **Disagreement per feature, break vs no break**, for DiCE, NICE, SHAP and PFI.
2. **Top-1 accuracy vs noise level**, one line per method, with confidence intervals.
3. **Null-test AUROC per method**, across break sizes.
4. **Correlated-feature case:** how each method spreads credit between Mom12m and Mom6m.
5. **Logistic-regression sanity check:** each method's ranking against the true coefficient change.
6. **Real-episode case studies** (2009 momentum crash, COVID 2020). These are illustration only, since there is no ground truth.

### Ablations
- Distance measure for the nearest unlike neighbour.
- Disagreement score: done on fake data, see `results/scoring_check/README.md`.
- Feature-copy order in NICE.
- Median labels vs decile labels.

## Where this project sits

This project brings together three lines of work, none of which covers the whole problem on its own.

- **Instance-based counterfactuals:** Native Guide (Delaney, Greene & Keane, 2021) and NICE (Brughmans et al., 2023). These explain a *single* model's prediction by borrowing features from a real nearest unlike neighbour, which gives sparse, plausible explanations. They have not been used to explain how a model *changes*.
- **Explaining model change and concept drift:**
  - Artelt et al. (2022) compare counterfactuals under an old and an adapted model. This is the core idea used here, but they use optimisation-based counterfactuals, simple models and standard datasets.
  - Hinder et al. (2022) score which features counterfactuals pick out as drifting.
  - Muschalik et al. (2022) explain model change through differences in permutation importance, and serve as a baseline here.

  None of these is tested on financial data, and none is compared head-to-head against SHAP.
- **Explainable ML for asset pricing:** Gu, Kelly & Xiu (2020) and Goswami & Uddin (2025) establish the models, the features and the very low signal-to-noise of monthly returns. They explain what a model has learned, but not what *broke* when the market changed.

This project applies the instance-based counterfactuals of the first line to the model-change problem of the second, in the noisy, non-stationary setting of the third. It adds a quantitative head-to-head of computed counterfactual (DiCE), instance-based counterfactual (NICE), SHAP and permutation-importance differences. The comparison runs on the same models, on planted breaks with a known ground truth, and includes a null test for refit noise.

## References

- Brughmans, Leyman & Martens (2023). *NICE: an algorithm for nearest instance counterfactual explanations.*
- Mothilal, Sharma & Tan (2020). *Explaining machine learning classifiers through diverse counterfactual explanations.* (DiCE)
- Delaney, Greene & Keane (2021). *Instance-based counterfactual explanations for time series classification.*
- Artelt et al. (2022). *Contrastive explanations for explaining model adaptations.*
- Hinder et al. (2022). *Contrasting explanation of concept drift.*
- Muschalik et al. (2022). *Agnostic explanation of model change based on feature importance.*
- Goswami & Uddin (2025). *Significance of predictors: revisiting stock return predictions using explainable AI.*
- Gu, Kelly & Xiu (2020). *Empirical asset pricing via machine learning.*
