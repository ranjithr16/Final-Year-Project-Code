import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark.toy import make_data
from src.models.train import train

# Settings and random numbers
cfg = yaml.safe_load((ROOT / "configs/toy.yaml").read_text())
rng = np.random.default_rng(cfg["seed"])


# Fresh data made with the old or new rule
def data(era):
    return make_data(cfg[f"{era}_weights"], cfg["rows"], cfg["noise"], rng)


# Make each era's data and train a model on it
models = {era: train(*data(era), cfg["model"], cfg["seed"]) for era in ("old", "new")}

tests = {era: data(era) for era in ("old", "new")}
for m, model in models.items():
    for t, (X, y) in tests.items():
        print(f"{m} model on {t} data: {model.score(X, y):.0%}")
