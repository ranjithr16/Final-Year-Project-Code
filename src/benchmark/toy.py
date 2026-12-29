import numpy as np
import pandas as pd


# Random features, labelled 1 if the weighted sum plus noise is in the top half
def make_data(weights, rows, noise, rng):
    X = pd.DataFrame(rng.normal(size=(rows, len(weights))), columns=list(weights)).round(3)
    score = X.values @ np.array(list(weights.values())) + rng.normal(scale=noise, size=rows)
    return X, (score > np.median(score)).astype(int)
