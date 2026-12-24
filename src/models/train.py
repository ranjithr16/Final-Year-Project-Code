from xgboost import XGBClassifier

# Fit an XGBoost classifier. Old and new models both use this, so settings always match.
def train(X, y, params, seed):
    return XGBClassifier(**params, random_state=seed).fit(X, y)
