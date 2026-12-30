import pandas as pd
from sklearn.metrics import log_loss


# How much worse the model gets when each feature is shuffled
def pfi(model, X, y, rng):
    base = log_loss(y, model.predict_proba(X)[:, 1])
    drops = {}
    for f in X:
        shuffled = X.assign(**{f: rng.permutation(X[f].values)})
        drops[f] = log_loss(y, model.predict_proba(shuffled)[:, 1]) - base
    return pd.Series(drops)
