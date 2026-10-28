"""End-to-end pipeline: MLBData.csv -> forecasts2027.csv.

Usage (from the project root):
    python scripts/run_all.py --config config/config.yaml

Steps:
    1. Load and clean the raw data.
    2. Build the modeling table (target seasons from config) and the forecast table.
    3. Shrink past K and HR rates towards the league rate (M from config).
    4. Fit the model chosen in config on all target seasons; each player is predicted
       by a model trained on exactly the features he has.
    5. Scale predicted rates to 600 PA and save the forecasts.
Intermediate tables are saved to the processed-data folder for inspection.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import load_raw, clean_data
from src.features import build_rows, build_forecast_table, walk_forward_split
from src.model import apply_shrinkage, fit_predict, model_factory


def save_tables(tables, folder):
    """Save each DataFrame in tables as <name>.csv in folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        data.to_csv(folder / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Forecast strikeouts and home runs per 600 PA.")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    paths, data_cfg, model_cfg = config["paths"], config["data"], config["model"]

    # 1. Data
    df = clean_data(load_raw(paths["raw"]))
    print(f"Cleaned data: {len(df)} player-seasons")

    # 2. Modeling and forecast tables
    table = pd.concat([build_rows(df, T) for T in data_cfg["target_years"]], ignore_index=True)
    forecast_table = build_forecast_table(df, forecast_year=data_cfg["forecast_year"])
    train_set, val_set, train_val_set, test_set = walk_forward_split(table, **data_cfg["split"])
    print(f"Modeling table: {len(table)} rows | forecast set: {len(forecast_table)} players")

    save_tables({
        "clean_data": df,
        "modeling_table": table,
        "train_set": train_set,
        "val_set": val_set,
        "test_set": test_set,
        "forecast_table": forecast_table,
    }, paths["processed"])

    # 3. Shrinkage towards the league rate
    league_k = np.average(table["target_k_rate"], weights=table["target_pa"])
    league_hr = np.average(table["target_hr_rate"], weights=table["target_pa"])
    shr = model_cfg["shrinkage"]
    shrink_args = (league_k, league_hr, shr["M_k"], shr["M_hr"])
    train_shrunk = apply_shrinkage(table, *shrink_args)
    fc_shrunk = apply_shrinkage(forecast_table, *shrink_args)

    # 4. Final model and predictions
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
    print(f"Model: {model_cfg['name']}")

    # 5. Scale to 600 PA and save
    scale = model_cfg["pa_scale"]
    forecasts = pd.DataFrame({
        "player_name": forecast_table["player_name"],
        "player_id": forecast_table["player_id"],
        "expectedStrikeOuts": pred["target_k_rate"] * scale,
        "expectedHomeRuns": pred["target_hr_rate"] * scale,
    }).round(1)

    assert forecasts["player_id"].is_unique, "Duplicate players in forecasts"
    assert not forecasts.isna().any().any(), "Missing values in forecasts"

    out_path = Path(paths["forecast"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(out_path, index=False)
    print(f"Saved {len(forecasts)} forecasts to {out_path}")


if __name__ == "__main__":
    main()