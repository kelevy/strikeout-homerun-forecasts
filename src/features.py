# src/features.py
import numpy as np
import pandas as pd

RATE_COLS = [
    ("strikeout", "k_rate"),
    ("home_run", "hr_rate"),
    ("walk", "bb_rate"),
    ("single", "1b_rate"),
    ("double", "2b_rate"),
    ("triple", "3b_rate"),
]
BT_COLS = ["avg_swing_speed", "avg_swing_length", "attack_angle", "attack_direction"]


def _weighted_mean(values, weights):
    """Weighted mean that skips NaN values (and their weights)."""
    mask = values.notna()
    if weights[mask].sum() == 0:
        return np.nan
    return np.average(values[mask], weights=weights[mask])


def build_rows(df, target_year, lookback=3, recency=(5, 4, 3), require_target=True):
    """One row per player for a target season.

    Features combine the player's seasons from target_year - lookback to target_year - 1.
    Box-score rates and bat-tracking metrics are weighted by recency x PA, skipping
    seasons where the values are missing; age in the target season, the number of prior
    seasons, total prior PA and PA per prior season are included as additional features.
    Targets are the K and HR rates in target_year.

    Parameters
    ----------
    df : cleaned player-season data
    target_year : season whose K and HR rates are the targets
    lookback : number of prior seasons combined into the features
    recency : weight per prior season, most recent first, e.g. (5, 4, 3) gives
        target_year - 1 weight 5, target_year - 2 weight 4, target_year - 3 weight 3.
        The default follows the Marcel projection system (Tom Tango).
    require_target : if False, return features only (for forecasting a season
        without outcomes)
    """

    # The earliest season can only serve as input: a target year needs at least one prior season in the data.
    if target_year - 1 < df["year"].min():
        raise ValueError(
            f"No prior seasons available for target_year={target_year} "
            f"(data starts in {df['year'].min()})"
        )

    # At least one recency weight is needed per lookback season; extra recency weights are ignored.
    if len(recency) < lookback:
        raise ValueError(f"recency needs at least {lookback} weights, got {len(recency)}")

    # Select the input seasons (for target 2026: 2023, 2024, 2025)
    prior = df[(df["year"] >= target_year - lookback) & (df["year"] < target_year)].copy()
    # Recency weight per season, most recent season highest
    prior["rec_w"] = prior["year"].map(
        {target_year - 1 - i: w for i, w in enumerate(recency)}
    )
    # Final weight per season: recency weight x plate appearances
    prior["w"] = prior["rec_w"] * prior["pa"]

    # Create the final feature table from prior table
    rows = []
    for pid, g in prior.groupby("player_id"):
        row = {
            "player_id": pid,
            "player_name": g["player_name"].iloc[0],
            "target_year": target_year,
            "n_seasons": g["year"].nunique(),
            "prior_pa": g["pa"].sum(),
            "pa_per_season": g["pa"].sum() / g["year"].nunique(),   # new
            "age": g["player_age"].iloc[g["year"].argmax()] + (target_year - g["year"].max()),
        }


        # Box-score rates: per-season rate, averaged with weights recency x PA
        for col, name in RATE_COLS:
            row[name] = _weighted_mean(g[col] / g["pa"], g["w"])

        # Bat tracking: seasonal averages, averaged with weights recency x PA
        for col in BT_COLS:
            row[col] = _weighted_mean(g[col], g["w"])

        rows.append(row)

    feats = pd.DataFrame(rows)

    if not require_target:
        return feats

    # Targets: K and HR rates in the target season (NaN where a target is not observed)
    target = df[
        (df["year"] == target_year) & (df["strikeout"].notna() | df["home_run"].notna())
    ][["player_id", "pa", "strikeout", "home_run"]].rename(columns={"pa": "target_pa"})
    target["target_k_rate"] = target["strikeout"] / target["target_pa"]
    target["target_hr_rate"] = target["home_run"] / target["target_pa"]

    # Keep only players with both prior seasons (features) and a target-season row
    return feats.merge(
        target[["player_id", "target_pa", "target_k_rate", "target_hr_rate"]],
        on="player_id",
        how="inner",
    )


def walk_forward_split(table, train_year=2024, val_year=2025, test_year=2026):
    """Walk-forward split of the modeling table by target season.

    Expanding-window walk-forward validation: every evaluation predicts a season
    the model has not seen.
    - training set: target train_year
    - validation set: target val_year, for choosing settings
    - training + validation set: targets train_year to val_year, for refitting the
    tuned model before the test
    - test set: target test_year, for the final error, used once
    """

    train_set = table[table["target_year"] == train_year].reset_index(drop=True)
    val_set = table[table["target_year"] == val_year].reset_index(drop=True)
    train_val_set = pd.concat([train_set, val_set], ignore_index=True)
    test_set = table[table["target_year"] == test_year].reset_index(drop=True)
    return train_set, val_set, train_val_set, test_set


def build_forecast_table(df, forecast_year=2027, min_ab=100, min_pa_if_ab_missing=400, **kwargs):
    """Feature rows for the forecast season, restricted to the forecast set.

    The forecast set is every player with at least min_ab AB in forecast_year - 1.
    Players whose AB is missing qualify if their PA is at least min_pa_if_ab_missing:
    no season with fewer than 100 AB exceeds 114 PA in the data. Extra keyword
    arguments (lookback, recency) are passed to build_rows.
    """
    last = df[df["year"] == forecast_year - 1]
    qualifies = (last["ab"] >= min_ab) | (last["ab"].isna() & (last["pa"] >= min_pa_if_ab_missing))
    fc_ids = last.loc[qualifies, "player_id"]

    feats = build_rows(df, forecast_year, require_target=False, **kwargs)
    return feats[feats["player_id"].isin(fc_ids)].reset_index(drop=True)

