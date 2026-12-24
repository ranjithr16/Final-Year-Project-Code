import numpy as np


# Random features, labelled 1 if the weighted sum plus noise is in the top half
def make_data(weights, rows, noise, rng):
    X = rng.normal(size=(rows, len(weights)))
    score = X @ np.array(list(weights.values())) + rng.normal(scale=noise, size=rows)
    return X, (score > np.median(score)).astype(int)
