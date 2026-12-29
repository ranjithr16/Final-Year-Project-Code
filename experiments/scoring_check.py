import contextlib, io, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.explain.dice_cf import dice_counterfactuals
from src.explain.nice_cf import nice_counterfactuals
from src.explain.shap_diff import shap_values
from src.models.train import train

warnings.filterwarnings("ignore")
FEATURES = list("ABCDE")
OUT = ROOT / "data/scoring_check"
cfg = yaml.safe_load((ROOT / "configs/scoring_check.yaml").read_text())


# fake data where D can be a look-alike of A
def make_data(a, structure, rows, noise, rng):
    corr, d_weight = cfg["structures"][structure]
    X = rng.normal(size=(rows, 5))
    X[:, 3] = corr * X[:, 0] + np.sqrt(1 - corr**2) * X[:, 3]
    X = pd.DataFrame(X, columns=FEATURES).round(3)
    score = X.values @ np.array([a, 1, 1, d_weight, 0]) + rng.normal(scale=noise, size=rows)
    return X, (score > np.median(score)).astype(int)


# how much worse the model gets when each feature is shuffled
def pfi(model, X, y, rng):
    base = log_loss(y, model.predict_proba(X)[:, 1])
    drops = []
    for f in FEATURES:
        Z = X.copy()
        Z[f] = rng.permutation(Z[f].values)
        drops.append(log_loss(y, model.predict_proba(Z)[:, 1]) - base)
    return np.array(drops)


# CounterShapley: split the counterfactual's push between the features it changed
def counter_shapley(model, Q, change):
    points, keys = [], []
    for i in range(len(Q)):
        changed = np.flatnonzero(change[i])
        for r in range(len(changed) + 1):
            for S in combinations(changed, r):
                x = Q[i].copy()
                x[list(S)] = Q[i][list(S)] + change[i][list(S)]
                points.append(x)
                keys.append((i, S))
    push = dict(zip(keys, model.predict(np.array(points), output_margin=True)))

    credit = np.zeros_like(change)
    for i in range(len(Q)):
        changed = list(np.flatnonzero(change[i]))
        n = len(changed)
        for j in changed:
            others = [c for c in changed if c != j]
            for r in range(n):
                weight = factorial(r) * factorial(n - r - 1) / factorial(n)
                for S in combinations(others, r):
                    credit[i, j] += weight * (push[i, tuple(sorted(S + (j,)))] - push[i, S])
    return credit


# run every method on one model
def explain(model, X, y, Q, test, seed, rng):
    pred = model.predict(Q)
    out = {"pred": pred, "shap": shap_values(model, Q).values, "pfi": pfi(model, *test, rng)}
    with contextlib.redirect_stderr(io.StringIO()):
        cfs = {"nice": nice_counterfactuals(model, X, y, Q),
               "dice": dice_counterfactuals(model, X, y, Q, seed)}
    booster = model.get_booster()
    for name, cf in cfs.items():
        found = ~cf.isna().any(axis=1).values
        diff = cf.values - Q.values
        change = np.where(found[:, None] & (np.abs(diff) > 1e-6), diff, 0.0)
        flip = np.zeros(len(Q), bool)
        flip[found] = model.predict(cf[found]) != pred[found]
        booster.feature_names = None
        out[f"{name}_credit"] = counter_shapley(model, Q.values, change)
        booster.feature_names = FEATURES
        out[f"{name}_d"], out[f"{name}_flip"] = change, flip
    return out


# one repeat of one setup: old model, every break size, and bootstrap refits
def run(seed, structure, rows, noise):
    path = OUT / f"{structure}_{rows}_{noise}_{seed}.npz"
    if path.exists():
        return f"{path.stem} already done"
    rng = np.random.default_rng([seed, list(cfg["structures"]).index(structure), rows, int(noise * 10)])
    Q = make_data(1, structure, cfg["queries"], noise, rng)[0]
    X, y = make_data(1, structure, rows, noise, rng)
    test = make_data(1, structure, cfg["test_rows"], noise, rng)
    data = {"old": (X, y, test)}
    for a in cfg["breaks"]:
        data[f"new{a}"] = (*make_data(a, structure, rows, noise, rng),
                           make_data(a, structure, cfg["test_rows"], noise, rng))
    for b in range(cfg["bootstraps"]):
        i = rng.integers(0, rows, rows)
        data[f"boot{b}"] = (X.iloc[i].reset_index(drop=True), y[i], test)

    results = {"Q": Q.values}
    for name, (X, y, test) in data.items():
        model = train(X, y, cfg["model"], 0)
        for key, value in explain(model, X, y, Q, test, seed, rng).items():
            results[f"{name}|{key}"] = value
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **results)
    os.rename(tmp, path)
    return path.stem


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(s, st, *setting) for s in range(cfg["repeats"])
             for st in cfg["structures"] for setting in cfg["settings"]]
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        jobs = [pool.submit(run, *t) for t in tasks]
        for n, job in enumerate(as_completed(jobs), 1):
            print(f"{n}/{len(tasks)} {job.result()}", flush=True)
