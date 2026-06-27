# =============================================================
#  src/feature_engineering.py
#  Creates all engineered features from raw signals.
#  Also applies IQR cap on engineered features (Layer 2).
#
#  Why IQR here and not in preprocess.py?
#    IQR targets engineered features like cpu_temp_delta_per_sec
#    and freq_drop. These columns do not exist until this file
#    runs. So IQR cap must come after feature creation.
#
#  IQR bounds are computed on training sessions only and
#  saved to disk so the same bounds apply to test data.
#
#  Input  : data/processed/thermal_cleaned.csv
#  Output : data/features/thermal_features.csv
#           data/features/iqr_bounds.json
# =============================================================

import os
import sys
import json
import numpy  as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    PROCESSED_DATA_FILE, DATA_FEATURES,
    MAX_FREQ_MHZ, TRAIN_SPLIT
)

# Engineered features that need IQR capping
# These are derived signals where sensor glitches create
# statistical outliers that physical bounds cannot catch
IQR_FEATURES = [
    'cpu_temp_delta_per_sec',
    'gpu_temp_delta_per_sec',
    'cpu_temp_acceleration',
    'freq_drop',
    'cpu_temp_above_trend',
]


def per_session(df, col, func):
    """
    Apply transformation within each session only.
    Prevents rolling/diff operations crossing session boundaries.
    """
    return df.groupby('session_id')[col].transform(func)


def add_temperature_features(df):
    """
    Temperature trend features — most predictive group.

    Key insight: where temperature is HEADING matters more
    than where it currently is. A device at 65°C rising at
    1.5°C/sec is more dangerous than one at 70°C cooling.
    """

    # Rate of change per second
    # Positive = heating up, Negative = cooling down
    df['cpu_temp_delta_per_sec'] = (
        per_session(df, 'cpu_temp_c', lambda x: x.diff()) / 5
    ).fillna(0)

    df['gpu_temp_delta_per_sec'] = (
        per_session(df, 'gpu_temp_c', lambda x: x.diff()) / 5
    ).fillna(0)

    # Acceleration — is the rate of rise speeding up?
    # Exponential runaway caught before crossing threshold
    df['cpu_temp_acceleration'] = (
        per_session(df, 'cpu_temp_delta_per_sec',
                    lambda x: x.diff())
    ).fillna(0)

    # Rolling mean — smooths noise, captures sustained buildup
    df['cpu_temp_trend_30s'] = per_session(
        df, 'cpu_temp_c',
        lambda x: x.rolling(window=6, min_periods=1).mean()
    )
    df['cpu_temp_trend_60s'] = per_session(
        df, 'cpu_temp_c',
        lambda x: x.rolling(window=12, min_periods=1).mean()
    )

    # Max in last 30s — captures recent spike even if cooled slightly
    df['cpu_temp_max_30s'] = per_session(
        df, 'cpu_temp_c',
        lambda x: x.rolling(window=6, min_periods=1).max()
    )

    # Gap between current temp and its own rolling average
    # Large positive = temp spiking above recent trend
    df['cpu_temp_above_trend'] = (
        df['cpu_temp_c'] - df['cpu_temp_trend_30s']
    )

    return df


def add_frequency_features(df):
    """
    Frequency features — captures CPU saturation and throttle state.
    """

    # Is CPU pegged at max? Maxed freq + rising temp = highest risk
    df['freq_saturated'] = (
        df['cpu0_freq_mhz'] >= MAX_FREQ_MHZ * 0.97
    ).astype(int)

    # How much headroom remains before hitting max?
    df['freq_headroom_mhz'] = MAX_FREQ_MHZ - df['cpu0_freq_mhz']

    # Sudden drop = throttle just happened in previous row
    df['freq_drop'] = (
        per_session(df, 'cpu0_freq_mhz', lambda x: x.diff())
    ).fillna(0)

    return df


def add_thermal_load_features(df):
    """
    Combined thermal features from CPU, GPU, and battery.
    All three heat sources together tell a fuller story.
    """

    # Weighted composite — CPU contributes most heat
    df['thermal_load_score'] = (
        df['cpu_temp_c']     * 0.50 +
        df['gpu_temp_c']     * 0.30 +
        df['battery_temp_c'] * 0.20
    )

    # Rolling average of composite score
    df['thermal_load_trend_30s'] = per_session(
        df, 'thermal_load_score',
        lambda x: x.rolling(window=6, min_periods=1).mean()
    )

    return df


def add_utilization_features(df):
    """
    CPU utilization features — sustained high load = heat buildup.
    """

    # How far below 100% is the busiest core?
    df['cpu_util_headroom'] = 100 - df[
        ['cpu0_util_pct', 'cpu1_util_pct']
    ].max(axis=1)

    # Average across both cores
    df['avg_cpu_util'] = (
        df['cpu0_util_pct'] + df['cpu1_util_pct']
    ) / 2

    # Sustained utilization over 30 seconds
    df['cpu_util_trend_30s'] = per_session(
        df, 'cpu0_util_pct',
        lambda x: x.rolling(window=6, min_periods=1).mean()
    )

    return df


def add_danger_zone_flag(df):
    """
    Binary flag: within 6°C of throttle threshold (78°C).
    Danger zone starts at 72°C.
    """
    df['in_danger_zone'] = (df['cpu_temp_c'] >= 72).astype(int)
    return df


def compute_iqr_bounds(df, features):
    """
    Compute IQR bounds from the given DataFrame (train only).

    Returns dict: {col: (lower_bound, upper_bound)}
    """
    bounds = {}
    for col in features:
        if col not in df.columns:
            continue
        Q1  = df[col].quantile(0.25)
        Q3  = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo  = Q1 - 1.5 * IQR
        hi  = Q3 + 1.5 * IQR
        bounds[col] = (round(float(lo), 4), round(float(hi), 4))

    return bounds


def apply_iqr_bounds(df, bounds):
    """
    Apply pre-computed IQR bounds to any DataFrame.
    Call with train bounds on both train and test data.
    """
    clipped = 0
    for col, (lo, hi) in bounds.items():
        if col in df.columns:
            bad     = ((df[col] < lo) | (df[col] > hi)).sum()
            df[col] = df[col].clip(lower=lo, upper=hi)
            clipped += bad
    return df, clipped


def engineer_features(df=None, save=True):
    """
    Full feature engineering pipeline with IQR cap.

    Flow:
      1. Add all engineered features
      2. Identify train sessions
      3. Compute IQR bounds from train sessions only
      4. Apply bounds to full dataset
      5. Save dataset + bounds
    """
    print("\nFeature Engineering")
    print("=" * 50)

    if df is None:
        df = pd.read_csv(
            PROCESSED_DATA_FILE, parse_dates=['timestamp']
        )
        print(f"Loaded {len(df):,} rows")

    before_cols = set(df.columns)

    # Add all feature groups
    df = add_temperature_features(df)
    df = add_frequency_features(df)
    df = add_thermal_load_features(df)
    df = add_utilization_features(df)
    df = add_danger_zone_flag(df)

    added = set(df.columns) - before_cols
    print(f"Added {len(added)} engineered features")

    # ── IQR Cap (Layer 2) ─────────────────────────────────────
    # Compute bounds on training sessions only
    sessions   = df['session_id'].unique().tolist()
    n_train    = int(len(sessions) * TRAIN_SPLIT)
    train_sess = sessions[:n_train]
    df_train   = df[df['session_id'].isin(train_sess)]

    print(f"\nComputing IQR bounds on {len(train_sess)} train sessions...")
    iqr_bounds = compute_iqr_bounds(df_train, IQR_FEATURES)

    print("IQR bounds computed:")
    for col, (lo, hi) in iqr_bounds.items():
        print(f"  {col:<30} [{lo:>8.3f}, {hi:>8.3f}]")

    # Apply to full dataset using train-derived bounds
    df, clipped = apply_iqr_bounds(df, iqr_bounds)
    print(f"\nIQR cap: corrected {clipped} values in engineered features")

    # Final dataset info
    print(f"\nFinal shape  : {df.shape}")
    print(f"Total columns: {len(df.columns)}")

    if save:
        os.makedirs(DATA_FEATURES, exist_ok=True)

        # Save dataset
        out_path = os.path.join(DATA_FEATURES, 'thermal_features.csv')
        df.to_csv(out_path, index=False)
        print(f"Saved → {out_path}")

        # Save IQR bounds so test data can use same bounds in pipeline
        bounds_path = os.path.join(DATA_FEATURES, 'iqr_bounds.json')
        with open(bounds_path, 'w') as f:
            json.dump(iqr_bounds, f, indent=2)
        print(f"Saved → {bounds_path}")

    return df, iqr_bounds


if __name__ == '__main__':
    engineer_features()