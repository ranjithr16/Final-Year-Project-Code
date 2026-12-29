import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark.toy import make_data
from src.explain.dice_cf import dice_counterfactuals
from src.explain.nice_cf import nice_counterfactuals
from src.explain.shap_diff import shap_values
from src.models.train import train

# Settings and random numbers
cfg = yaml.safe_load((ROOT / "configs/toy.yaml").read_text())
rng = np.random.default_rng(cfg["seed"])


# Fresh data made with the old or new rule
def data(era):
    return make_data(cfg[f"{era}_weights"], cfg["rows"], cfg["noise"], rng)


# Make each era's data and train a model on it
train_sets = {era: data(era) for era in ("old", "new")}
models = {era: train(*train_sets[era], cfg["model"], cfg["seed"]) for era in train_sets}

tests = {era: data(era) for era in ("old", "new")}
for m, model in models.items():
    for t, (X, y) in tests.items():
        print(f"{m} model on {t} data: {model.score(X, y):.0%}")

# Ask both models about the same stocks
queries = tests["new"][0].head(cfg["queries"])
answers = {}
for era, model in models.items():
    X, y = train_sets[era]
    answers[era] = {
        "DiCE": dice_counterfactuals(model, X, y, queries, cfg["seed"]),
        "NICE": nice_counterfactuals(model, X, y, queries),
        "SHAP": shap_values(model, queries),
    }

# Counterfactuals should flip the prediction and change few features
for era, model in models.items():
    for method in ("DiCE", "NICE"):
        cfs = answers[era][method]
        flipped = (model.predict(cfs) != model.predict(queries)).mean()
        changed = (cfs != queries).sum(axis=1).mean()
        print(f"{era} model, {method}: {flipped:.0%} flipped, {changed:.1f} features changed")

# What each method says about one stock
print("\nstock\n", queries.head(1).to_string(index=False))
for era in models:
    for method, answer in answers[era].items():
        print(f"\n{era} model, {method}\n", answer.head(1).round(2).to_string(index=False))
