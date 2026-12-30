import numpy as np
import pandas as pd


# Random features, labelled 1 if the weighted sum plus noise is in the top half
# lookalike > 0 makes D a noisy copy of A
def make_data(weights, rows, noise, rng, lookalike=0):
    X = pd.DataFrame(rng.normal(size=(rows, len(weights))), columns=list(weights))
    if lookalike:
        X["D"] = lookalike * X["A"] + np.sqrt(1 - lookalike**2) * X["D"]
    X = X.round(3)
    score = X.values @ np.array(list(weights.values())) + rng.normal(scale=noise, size=rows)
    return X, (score > np.median(score)).astype(int)
