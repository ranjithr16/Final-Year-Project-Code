import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/toy"
sys.path.insert(0, str(ROOT))
from src.benchmark.toy import make_data
from src.eval.localisation import disagreement, place
from src.explain.dice_cf import dice_counterfactuals
from src.explain.nice_cf import nice_counterfactuals
from src.explain.shap_diff import shap_values
from src.models.train import train

# Settings and random numbers
cfg = yaml.safe_load((ROOT / "configs/toy.yaml").read_text())
rng = np.random.default_rng(cfg["seed"])


# Fresh data made with the old, new or same rule
def data(era):
    return make_data(cfg[f"{era}_weights"], cfg["rows"], cfg["noise"], rng)


# Make each era's data and train a model on it
train_sets = {era: data(era) for era in ("old", "new", "same")}
models = {era: train(*train_sets[era], cfg["model"], cfg["seed"]) for era in train_sets}

tests = {era: data(era) for era in ("old", "new")}
for m, model in models.items():
    for t, (X, y) in tests.items():
        print(f"{m} model on {t} data: {model.score(X, y):.0%}")

# Ask every model about the same stocks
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

# How much each feature's role changed, when one broke and when nothing did
broken = cfg["broken"]
runs = {f"{broken} broken": "new", "nothing broken": "same"}
changes = pd.DataFrame({
    (method, run): disagreement(method, (answers["old"][method], models["old"]),
                                (answers[era][method], models[era]), queries)
    for method in answers["old"] for run, era in runs.items()
}).T
print("\nchange in each feature's role\n", changes.round(3).to_string())
for method in answers["old"]:
    print(f"{method}: {broken} came {place(changes.loc[(method, f'{broken} broken')], broken):g} of {changes.shape[1]}")

# Save the numbers, the settings and a chart. Each method has its own units, so its own axis
OUT.mkdir(parents=True, exist_ok=True)
changes.round(4).to_csv(OUT / "changes.csv", index_label=["method", "run"])
(OUT / "config.yaml").write_text((ROOT / "configs/toy.yaml").read_text())

fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
for ax, method in zip(axes, answers["old"]):
    for offset, colour, run in ((-0.2, "#257de0", f"{broken} broken"), (0.2, "#a6a6a6", "nothing broken")):
        bars = ax.bar(np.arange(changes.shape[1]) + offset, changes.loc[(method, run)], 0.36, color=colour, label=run)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, color="#666666", padding=2)
    ax.set_title(method)
    ax.set_xticks(range(changes.shape[1]), changes.columns)
    ax.set_xlabel("feature")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("change in role, old vs new model")
fig.suptitle(f"Which feature changed most after retraining? (one run, {broken} broken)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
fig.savefig(OUT / "changes.png", dpi=200)
