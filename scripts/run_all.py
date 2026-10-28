"""End-to-end pipeline: MLBData.csv -> forecasts2027.csv.

Usage (from the project root):
    python scripts/run_all.py --config config/config.yaml

Steps:
    1. Load and clean the raw data.
    2. Build the modeling table (target seasons from config) and the forecast table.
    3. Fit the model chosen in config on all target seasons and forecast K and HR
       per 600 PA (shrinkage towards the league rate, then the configured model;
       each player is predicted by a model trained on exactly the features he has).
    4. Save the forecasts.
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
from src.forecast import make_forecasts, save_forecasts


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

    # 3. Final model and forecasts
    forecasts = make_forecasts(table, forecast_table, model_cfg)
    print(f"Model: {model_cfg['name']}")

    # 4. Save
    out_path = Path(paths["forecast"])
    save_forecasts(forecasts, out_path)
    print(f"Saved {len(forecasts)} forecasts to {out_path}")

if __name__ == "__main__":
    main()