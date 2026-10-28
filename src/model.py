# src/model.py
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PA_SCALE = 600

FEATURES = [
    "k_rate", "hr_rate", "bb_rate", "1b_rate", "2b_rate", "3b_rate",
    "avg_swing_speed", "avg_swing_length", "attack_angle", "attack_direction",
    "age", "n_seasons", "pa_per_season"
]

BT_COLS = ["avg_swing_speed", "avg_swing_length", "attack_angle", "attack_direction"]


def weighted_rmse(y_true, y_pred, weights):
    """PA-weighted RMSE of rates, expressed per 600 PA."""
    err2 = (np.asarray(y_pred) - np.asarray(y_true)) ** 2
    return np.sqrt(np.average(err2, weights=weights)) * PA_SCALE


def weighted_bias(y_true, y_pred, weights):
    """PA-weighted mean error (prediction - truth), per 600 PA. Positive = over-prediction."""
    return np.average(np.asarray(y_pred) - np.asarray(y_true), weights=weights) * PA_SCALE


def evaluate(eval_set, pred_k, pred_hr, name):
    """One row of scores for a model on an evaluation set."""
    w = eval_set["target_pa"]
    return {
        "model": name,
        "K RMSE": weighted_rmse(eval_set["target_k_rate"], pred_k, w),
        "K bias": weighted_bias(eval_set["target_k_rate"], pred_k, w),
        "HR RMSE": weighted_rmse(eval_set["target_hr_rate"], pred_hr, w),
        "HR bias": weighted_bias(eval_set["target_hr_rate"], pred_hr, w),
    }


def shrink(rate, n, league, M):
    """Shrink past rates towards the league rate (Marcel-style regression to the mean).

    Equivalent to adding M plate appearances of league-average performance to each
    player's history: (n * rate + M * league) / (n + M). Players with little history
    (n small relative to M) are pulled strongly towards the league rate.
    """
    return (n * rate + M * league) / (n + M)


def apply_shrinkage(data, league_k, league_hr, M_k, M_hr):
    """Replace the past K and HR rates by their shrunk versions."""
    d = data.copy()
    d["k_rate"] = shrink(d["k_rate"], d["prior_pa"], league_k, M_k)
    d["hr_rate"] = shrink(d["hr_rate"], d["prior_pa"], league_hr, M_hr)
    return d


def fit_predict(make_model, train, predict_on, target, features=FEATURES):
    """Predict each row with a model trained on exactly the features that row has.

    Rows of predict_on are grouped by which features are available (not NaN). For each
    group, a fresh model from make_model() is fitted on the training rows that have those
    features, using only those features, weighted by target-season PA (normalized to
    mean 1). No missing value is filled.
    """
    preds = pd.Series(np.nan, index=predict_on.index)
    available = predict_on[features].notna()

    for pattern, rows in available.groupby(features).groups.items():
        cols = [f for f, ok in zip(features, pattern) if ok]
        tr = train.dropna(subset=cols)
        w = tr["target_pa"] / tr["target_pa"].mean()
        model = make_model()
        if isinstance(model, Pipeline):
            model.fit(tr[cols], tr[target], **{f"{model.steps[-1][0]}__sample_weight": w})
        else:
            model.fit(tr[cols], tr[target], sample_weight=w)
        preds.loc[rows] = model.predict(predict_on.loc[rows, cols])

    return preds.to_numpy()


def make_ridge(alpha):
    """Ridge regression on standardized features."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def make_xgb(depth, n_trees, learning_rate):
    """Gradient-boosted trees, kept small for the limited training data."""
    from xgboost import XGBRegressor   # imported here so xgboost is only needed if used
    return XGBRegressor(max_depth=depth, n_estimators=n_trees, learning_rate=learning_rate,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                        random_state=0)


def model_factory(model_cfg, target):
    """Return a function that creates the configured model for one target
    ('k' or 'hr'), or None for shrinkage, which needs no fitting."""
    name = model_cfg["name"]
    if name == "shrinkage":
        return None
    if name == "linear":
        from sklearn.linear_model import LinearRegression
        return LinearRegression
    if name == "ridge":
        alpha = model_cfg["ridge"][f"alpha_{target}"]
        return lambda: make_ridge(alpha)
    if name == "xgboost":
        p = model_cfg["xgboost"][target]
        return lambda: make_xgb(p["depth"], p["n_trees"], p["learning_rate"])
    raise ValueError(f"Unknown model '{name}'; choose shrinkage, linear, ridge or xgboost")