import contextlib
import io
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark.toy import make_data
from src.eval.localisation import role_change
from src.explain.dice_cf import dice_counterfactuals
from src.explain.nice_cf import nice_counterfactuals
from src.explain.pfi_diff import pfi
from src.explain.shap_diff import shap_values
from src.models.train import train

warnings.filterwarnings("ignore")
CONFIG = Path(os.environ.get("CONFIG", ROOT / "configs/which_feature.yaml"))
OUT = ROOT / "data" / CONFIG.stem
cfg = yaml.safe_load(CONFIG.read_text())


# Every rule we retrain on: nothing broken, then one feature broken at a time
def rules():
    w = cfg["weights"]
    out = {("nothing", 1): w}
    for f in w:
        if w[f]:
            out |= {(f, size): {**w, f: w[f] * size} for size in cfg["breaks"]}
    return out | {(f, "wakes up"): {**w, f: v} for f, v in cfg["wakes_up"].items()}


# Train a model on fresh data and run every method on it
def ask(weights, setup, queries, seed, rng):
    X, y = make_data(weights, rng=rng, **setup)
    model = train(X, y, cfg["model"], seed)
    with contextlib.redirect_stderr(io.StringIO()):
        answers = {"DiCE": dice_counterfactuals(model, X, y, queries, seed),
                   "NICE": nice_counterfactuals(model, X, y, queries),
                   "SHAP": shap_values(model, queries)}
    flipped = {m: (model.predict(answers[m]) != model.predict(queries)).mean() for m in ("DiCE", "NICE")}
    test = make_data(weights, rng=rng, **{**setup, "rows": cfg["test_rows"]})
    return model, answers, pfi(model, *test, rng), flipped


# One repeat of one setup: change per feature for every method and every rule
def run(name, seed):
    path = OUT / f"{name}_{seed}.csv"
    if path.exists():
        return path.stem
    setup = cfg["setups"][name]
    rng = np.random.default_rng([seed, list(cfg["setups"]).index(name)])
    queries = make_data(cfg["weights"], rng=rng, **{**setup, "rows": cfg["queries"]})[0]
    old, old_answers, old_pfi, _ = ask(cfg["weights"], setup, queries, seed, rng)

    rows = []
    for (feature, size), weights in rules().items():
        new, answers, new_pfi, flipped = ask(weights, setup, queries, seed, rng)
        changes = {m: role_change(m, (old_answers[m], old), (answers[m], new), queries) for m in answers}
        changes["PFI"] = new_pfi - old_pfi
        rows += [{"setup": name, "seed": seed, "broken": feature, "size": size, "method": m,
                  "flipped": flipped.get(m), **change} for m, change in changes.items()]
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.rename(tmp, path)
    return path.stem


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(name, seed) for name in cfg["setups"] for seed in range(cfg["repeats"])]
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        jobs = [pool.submit(run, *t) for t in tasks]
        for n, job in enumerate(as_completed(jobs), 1):
            print(f"{n}/{len(tasks)} {job.result()}", flush=True)
