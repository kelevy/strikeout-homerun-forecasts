# src/data.py
from pathlib import Path
import pandas as pd
import numpy as np


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the corrections identified in 01_data_exploration.ipynb."""
    df = df.copy()

    # Exact duplicate rows (Acuña Jr., Neto: every season appears twice)
    df = df.drop_duplicates().reset_index(drop=True)

    # Joshua Báez 2026: home_run and strikeout swapped
    # (33 HR on 23 hits; hit identity implies 7 HR, which equals the recorded K)
    mask = (df["player_id"] == 695491) & (df["year"] == 2026)
    df.loc[mask, ["home_run", "strikeout"]] = df.loc[mask, ["strikeout", "home_run"]].values

    # Jac Caglianone 2026: implausible average swing speed of 100.0 mph
    mask = (df["player_id"] == 695506) & (df["year"] == 2026)
    df.loc[mask, "avg_swing_speed"] = np.nan

    return df


def save_clean(df: pd.DataFrame, path: Path) -> None:
    """Write the cleaned data, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)