import numpy as np
import pandas as pd
from nice import NICE


# Copy values from the nearest real row with the other prediction until the model flips
def nice_counterfactuals(model, X, y, queries):
    explainer = NICE(
        X_train=X.values,
        y_train=y,
        predict_fn=model.predict_proba,
        cat_feat=[],
        num_feat=list(range(X.shape[1])),
        optimization="sparsity",
        justified_cf=False,
    )
    cfs = [explainer.explain(q[None]) for q in queries.values]
    return pd.DataFrame(np.vstack(cfs).astype(float), columns=X.columns, index=queries.index)
