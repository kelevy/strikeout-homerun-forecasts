# src/forecast.py
import numpy as np
import pandas as pd

from src.model import apply_shrinkage, fit_predict, model_factory


def make_forecasts(table, forecast_table, model_cfg):
    """Fit the configured model on the modeling table and forecast K and HR per
    plate-appearance scale (e.g. 600 PA) for every player in the forecast table.

    League rates are estimated on the modeling table; shrinkage strength and model
    settings come from model_cfg. Each player is predicted by a model trained on
    exactly the features he has.
    """
    league_k = np.average(table["target_k_rate"], weights=table["target_pa"])
    league_hr = np.average(table["target_hr_rate"], weights=table["target_pa"])
    shr = model_cfg["shrinkage"]
    shrink_args = (league_k, league_hr, shr["M_k"], shr["M_hr"])
    train_shrunk = apply_shrinkage(table, *shrink_args)
    fc_shrunk = apply_shrinkage(forecast_table, *shrink_args)

    pred = {}
    for short, target, rate, league in [("k", "target_k_rate", "k_rate", league_k),
                                        ("hr", "target_hr_rate", "hr_rate", league_hr)]:
        make_model = model_factory(model_cfg, short)
        if make_model is None:
            # Shrinkage only: the shrunk rate is the forecast; players without
            # past rates get the league rate (no evidence, so full shrinkage)
            pred[target] = fc_shrunk[rate].fillna(league).to_numpy()
        else:
            pred[target] = fit_predict(make_model, train_shrunk, fc_shrunk, target)

    scale = model_cfg["pa_scale"]
    return pd.DataFrame({
        "player_name": forecast_table["player_name"],
        "player_id": forecast_table["player_id"],
        "expectedStrikeOuts": pred["target_k_rate"] * scale,
        "expectedHomeRuns": pred["target_hr_rate"] * scale,
    })


def save_forecasts(forecasts, path):
    """Check and save the forecasts as CSV (one decimal)."""
    assert forecasts["player_id"].is_unique, "Duplicate players in forecasts"
    assert not forecasts.isna().any().any(), "Missing values in forecasts"
    path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.round(1).to_csv(path, index=False)