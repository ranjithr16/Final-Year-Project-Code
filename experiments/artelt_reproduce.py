from copy import deepcopy
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from ceml.sklearn import generate_counterfactual
from sklearn.naive_bayes import GaussianNB

OUT = Path(__file__).resolve().parents[1] / "results/artelt_blobs"


# 200 points around each centre, drawn in the same order as Artelt's script
def blobs(centres):
    X = [np.random.multivariate_normal(c, np.eye(2)) for c in centres for _ in range(200)]
    return np.array(X), np.repeat(range(len(centres)), 200)


# Same seed, data and model as Artelt's model_feature_drift.py
np.random.seed(42)
X0, y0 = blobs([[0, 0], [5, 0]])
X1, y1 = blobs([[5, 5]])
queries, _ = blobs([[0, 5]])
old = GaussianNB().partial_fit(X0, y0, classes=[0, 1])
new = deepcopy(old).partial_fit(X1, y1)

# Their counterfactual tool, with the free SCS solver instead of MOSEK
rows = []
for x in queries:
    if old.predict([x])[0] != 0 or new.predict([x])[0] != 0:
        continue
    a, b = (generate_counterfactual(m, x, y_target=1, return_as_dict=False, optimizer="mp",
                                    optimizer_args={"solver": cp.SCS})[2] for m in (old, new))
    rows.append(a - b)

# Lower quarter, middle and upper quarter, to compare with the boxes in their Figure 2
diff = pd.DataFrame(rows, columns=["feature 1", "feature 2"])
table = diff.quantile([0.25, 0.5, 0.75]).round(2)
OUT.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT / "their_tool.csv", index_label="quantile")
print(len(diff), "points\n", table)
