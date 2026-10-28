# 2027 Strikeout and Home Run Forecasts

Forecasts of strikeouts (K) and home runs (HR) per 600 plate appearances for the 2027 MLB
season, for every batter with at least 100 at-bats in 2026. Built for a technical
exercise, using the provided `MLBData.csv` (2023–2026, batters with at least 10 PA in a
given season).

## Results

The final model is a ridge regression on past rates shrunk towards the league rate, with
box-score rates, bat-tracking metrics, age and playing time as features. On the held-out
2026 season (fitted on 2024–2025 targets only):

| Model | K RMSE per 600 PA | HR RMSE per 600 PA |
|---|---|---|
| League average | 37.84 | 8.67 |
| Own past rate | 28.35 | 8.19 |
| Shrinkage towards league rate | 22.21 | 6.98 |
| **Ridge regression (final)** | **22.24** | **6.59** |
| Noise floor (chance alone) | 13.97 | 5.83 |

The output `outputs/forecasts2027.csv` contains 455 players with the columns `player_name`,
`player_id`, `expectedStrikeOuts` and `expectedHomeRuns`.

## Quick start

1. The data file is included at `data/raw/MLBData.csv`.
2. Create and activate the environment:
   ```bash
   conda env create -f environment.yml
   conda activate strikeout-homerun-forecasts
   ```
3. Run the pipeline from the project root:
   ```bash
   python scripts/run_all.py --config config/config.yaml
   ```

The script cleans the data, builds the features, fits the final model and writes
`outputs/forecasts2027.csv`. Intermediate tables are saved to `data/processed/`.

## Method

1. **Data cleaning**: Exact duplicate rows are removed (two players
   duplicated in every season), one row with home runs and strikeouts swapped is corrected,
   and one implausible swing speed (100 mph) is set to missing.
2. **Features and split**: For each player and target season, up to three
   prior seasons are combined into per-PA rates (K, HR, BB, 1B, 2B, 3B) and bat-tracking
   averages, weighted by recency (5/4/3) × PA; missing seasons are skipped per feature. Age,
   number of prior seasons, total prior PA and PA per season are added. The modeling table
   is split by target season for expanding-window walk-forward validation: training 2024,
   validation 2025, test 2026, plus a combined training + validation set (2024–2025) for
   refitting the chosen model before the test.
3. **Model selection**: Models are compared from simple to complex on
   the validation season. Past K and HR rates are first shrunk towards the league rate, more
   strongly for short histories (Marcel-style regression to the mean; M = 100 PA for K, 200
   for HR). The chosen model is a ridge regression on the shrunk rates and the other
   features, fitted separately for K and HR and weighted by target-season PA; each player
   is predicted by a model trained on exactly the features he has, so no missing value is
   filled. The final setup is evaluated once on the 2026 test season (trained on 2024–2025).
4. **Forecast**: The chosen model is refitted on all three target seasons,
   and predicted rates are scaled to 600 PA.

## Project structure

```
├── config/config.yaml          # paths, target seasons, chosen model and tuned settings
├── data/
│   ├── raw/                    # MLBData.csv 
│   └── processed/              # intermediate tables written by the script (not tracked)
├── notebooks/
│   ├── 01_data_exploration.ipynb   # data checks and corrections
│   ├── 02_features.ipynb           # modeling table, walk-forward split, feature analysis
│   ├── 03_model_selection.ipynb    # model comparison, tuning, test evaluation
│   └── 04_forecast.ipynb           # final fit and 2027 forecasts
├── src/
│   ├── config.py               # config loading
│   ├── data.py                 # loading and cleaning
│   ├── features.py             # feature construction, split, forecast set
│   ├── model.py                # shrinkage, models, fitting, evaluation
│   └── forecast.py             # final fit, 600 PA scaling, saving
├── scripts/run_all.py          # end-to-end pipeline
├── figures/                    # figures from the notebooks
├── outputs/forecasts2027.csv   # final forecasts
└── environment.yml
```

## Configuration

The model used by the script is set in `config/config.yaml`:

```yaml
model:
  name: ridge        # shrinkage | linear | ridge | xgboost
```

The tuned settings for each model (shrinkage strength M, ridge penalty α, XGBoost
parameters) are stored in the same file, as chosen in `03_model_selection.ipynb`.