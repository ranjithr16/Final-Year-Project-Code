import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import bootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/twin_split"
sys.path.insert(0, str(ROOT))
from src.benchmark.toy import make_data
from src.eval.localisation import role
from src.explain.nice_cf import nice_counterfactuals
from src.explain.shap_diff import shap_values
from src.models.train import train

CONFIG = ROOT / "configs/twin_split.yaml"
cfg = yaml.safe_load(CONFIG.read_text())
W, KEYS = cfg["weights"], ["method", "noise", "lookalike"]
FEATURES = list(W)


# Each feature's role in the old model, a retrain with nothing broken, and retrains with B broken
def run(task):
    seed, name, lookalike = task
    setup = {**cfg["noise_levels"][name], "lookalike": lookalike}
    rng = np.random.default_rng([9, seed, setup["rows"], int(lookalike * 10)])
    queries = make_data(W, rng=rng, **{**setup, "rows": cfg["queries"]})[0]
    rules = {"old": W, "same": W} | {f"B x {s}": {**W, "B": W["B"] * s} for s in cfg["breaks"]}
    rows = []
    for rule, weights in rules.items():
        X, y = make_data(weights, rng=rng, **setup)
        model = train(X, y, cfg["model"], seed)
        answers = {"SHAP": shap_values(model, queries), "NICE": nice_counterfactuals(model, X, y, queries)}
        rows += [{"method": m, "noise": name, "lookalike": lookalike, "seed": seed, "rule": rule,
                  **role(m, a, model, queries)} for m, a in answers.items()]
    return rows


# Mean with a 95% BCa bootstrap range over the repeats
def mean_range(x):
    ci = bootstrap((x,), np.mean, n_resamples=30000, batch=1000, method="BCa",
                   rng=np.random.default_rng(0)).confidence_interval
    return pd.Series({"gain": x.mean(), "low": ci.low, "high": ci.high})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(s, n, c) for s in range(cfg["repeats"]) for n in cfg["noise_levels"] for c in cfg["lookalikes"]]
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        roles = pd.DataFrame([r for rows in pool.map(run, tasks) for r in rows])
    roles = roles.set_index(["rule", *KEYS, "seed"])[FEATURES]
    old = roles.loc["old"]
    change = pd.concat({r: roles.loc[r] - old for r in roles.index.unique("rule") if r != "old"}, names=["rule"])
    change["A + D"] = change["A"] + change["D"]

    # nothing broken: how much do A and D wobble alone, and added together
    same = change.loc["same"].groupby(KEYS)
    wobble = same[FEATURES + ["A + D"]].std()
    wobble["A vs D correlation"] = same.apply(lambda g: g["A"].corr(g["D"]))
    wobble.round(3).to_csv(OUT / "wobble.csv")

    # B broken: is it found, scoring the twins separately or as one feature
    b = change.drop("same").abs()
    apart = b["B"] >= b[FEATURES].max(axis=1)
    together = b["B"] >= b[["B", "C", "E", "A + D"]].max(axis=1)
    found = 100.0 * pd.DataFrame({"twins apart": apart, "twins together": together})
    gain = (found["twins together"] - found["twins apart"]).groupby(KEYS + ["seed"]).mean()
    table = found.groupby(KEYS).mean().join(gain.groupby(KEYS).apply(lambda x: mean_range(x.values)).unstack())
    table.round(1).to_csv(OUT / "found_B.csv")

    (OUT / "config.yaml").write_text(CONFIG.read_text())
    print(wobble.round(3).to_string())
    print(table.round(1).to_string())
