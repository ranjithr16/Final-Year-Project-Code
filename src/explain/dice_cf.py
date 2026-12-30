import dice_ml
import numpy as np
import pandas as pd


# Search for made-up values that flip the model. Random mode never starts from real rows
def dice_counterfactuals(model, X, y, queries, seed):
    data = dice_ml.Data(
        dataframe=X.assign(winner=y),
        continuous_features=list(X),
        outcome_name="winner",
    )
    explainer = dice_ml.Dice(data, dice_ml.Model(model=model, backend="sklearn"), method="random")

    # Seed here, not inside DiCE. Its own seed gives every feature the same random numbers
    np.random.seed(seed)
    result = explainer.generate_counterfactuals(queries, total_CFs=1, desired_class="opposite")

    # Blank row if no counterfactual was found
    blank = np.full(X.shape[1], np.nan)
    found = [ex.final_cfs_df for ex in result.cf_examples_list]
    cfs = [blank if f is None or f.empty else f[list(X)].values[0] for f in found]
    return pd.DataFrame(np.vstack(cfs).astype(float), columns=X.columns, index=queries.index)
