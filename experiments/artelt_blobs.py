import contextlib
import io
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/artelt_blobs"
sys.path.insert(0, str(ROOT))
from src.eval.localisation import disagreement
from src.explain.dice_cf import dice_counterfactuals
from src.explain.nice_cf import nice_counterfactuals
from src.explain.shap_diff import shap_values
from src.models.train import train

warnings.filterwarnings("ignore")
CONFIG = ROOT / "configs/artelt_blobs.yaml"
cfg = yaml.safe_load(CONFIG.read_text())
FEATURES = ["feature 1", "feature 2"]


# Points around each centre, labelled with that group's class
def blobs(groups, rng):
    X = np.vstack([rng.normal(centre, 1, (cfg["points"], 2)) for centre, _ in groups])
    return pd.DataFrame(X, columns=FEATURES), np.repeat([label for _, label in groups], cfg["points"])


# Train a model and run every method on it
def ask(X, y, queries, seed):
    model = train(X, y, cfg["model"], seed)
    with contextlib.redirect_stderr(io.StringIO()):
        return model, {"DiCE": dice_counterfactuals(model, X, y, queries, seed),
                       "NICE": nice_counterfactuals(model, X, y, queries),
                       "SHAP": shap_values(model, queries)}


# One repeat: how much each feature's role changed after the update
def run(seed):
    rng = np.random.default_rng([5, seed])
    X0, y0 = blobs(cfg["old_blobs"], rng)
    queries, _ = blobs([[cfg["query_blob"], 0]], rng)

    # Centre on the old data, because our scoring reads above 0 as a high value
    mean, sd = X0.mean(), X0.std()
    tidy = lambda X: ((X - mean) / sd).round(3)
    old, before = ask(tidy(X0), y0, tidy(queries), seed)

    rows = []
    for name, group in cfg["new_blob"].items():
        X1, y1 = blobs([group], rng)
        X, y = pd.concat([X0, X1], ignore_index=True), np.concatenate([y0, y1])
        new, after = ask(tidy(X), y, tidy(queries), seed)
        rows += [{"run": name, "method": m, "seed": seed,
                  "flipped": np.nan if m == "SHAP" else (new.predict(after[m]) != new.predict(tidy(queries))).mean(),
                  **disagreement(m, (before[m], old), (after[m], new), tidy(queries))} for m in before]
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        df = pd.DataFrame([r for rows in pool.map(run, range(cfg["repeats"])) for r in rows])

    # Average change per feature, and how often feature 2 changed most
    df["feature 2 first (%)"] = 100.0 * (df["feature 2"] > df["feature 1"])
    table = df.groupby(["run", "method"])[FEATURES + ["feature 2 first (%)", "flipped"]].mean().round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "our_methods.csv")
    (OUT / "config.yaml").write_text(CONFIG.read_text())
    print(table.to_string())
