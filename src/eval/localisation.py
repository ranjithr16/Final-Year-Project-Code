import numpy as np


# One number per feature for one model: which way, and how much, it pushes towards winning
def role(method, answer, model, queries):
    # SHAP keeps its amounts, flipped for low values so "high is good" is always positive
    if method == "SHAP":
        return (answer * np.sign(queries)).mean()
    # DiCE and NICE only count direction, reversed for stocks already predicted to win
    towards_win = np.where(model.predict(queries) == 0, 1, -1)
    return np.sign((answer - queries).round(6)).mul(towards_win, axis=0).mean()


# How each feature's role changed between two models, up or down
def role_change(method, old, new, queries):
    return role(method, *new, queries) - role(method, *old, queries)


# The size of that change, which is what gets ranked
def disagreement(method, old, new, queries):
    return role_change(method, old, new, queries).abs()


# Where the broken feature ranks, 1 = most changed. Ties share the average place
def place(change, broken):
    return change.rank(ascending=False)[broken]
