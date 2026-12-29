import pandas as pd
import xgboost as xgb


# Credit each feature gets for each prediction. Positive = pushes towards winning
def shap_values(model, queries):
    credit = model.get_booster().predict(xgb.DMatrix(queries), pred_contribs=True)
    return pd.DataFrame(credit[:, :-1], columns=queries.columns, index=queries.index)
