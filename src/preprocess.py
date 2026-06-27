# =============================================================
#  src/preprocess.py
#  Cleans and prepares the raw dataset.
#
#  Two-layer outlier handling strategy:
#    Layer 1 — Physical clip on raw signals
#              Based on hardware specs. Absolute limits.
#              Example: CPU temp cannot exceed 95°C physically.
#
#    Layer 2 — IQR cap on engineered features
#              Based on data statistics from TRAIN SET ONLY.
#              Applied to both train and test using train bounds.
#              Example: temp_delta_per_sec spike from sensor glitch.
#
#  Class imbalance:
#    Handled via scale_pos_weight in LightGBM.
#    NOT SMOTE — SMOTE creates physically incoherent fake rows
#    by interpolating between time-series samples.
#
#  Input  : data/raw/thermal_dataset_50k.csv
#  Output : data/processed/thermal_cleaned.csv
# =============================================================

import os
import sys
import json
import numpy  as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RAW_DATA_FILE, PROCESSED_DATA_FILE, DATA_PROCESSED,
    CLIP_RULES, TRAIN_SPLIT
)


# -------------------------------------------------------------
# Engineered features where IQR cap is applied.
# Raw signals use physical clip (defined in config.py).
# These derived features can have statistical outliers from
# sensor glitches that physical bounds cannot catch.
# -------------------------------------------------------------
IQR_FEATURES = [
    'cpu_temp_delta_per_sec',   # sensor spike → unrealistic rate of change
    'gpu_temp_delta_per_sec',   # same
    'cpu_temp_acceleration',    # second derivative — amplifies noise
    'freq_drop',                # sudden glitch looks like -2500 MHz drop
    'cpu_temp_above_trend',     # gap from rolling mean — can spike
]


def load_raw(path=None):
    path = path or RAW_DATA_FILE
    df   = pd.read_csv(path, parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns from {path}")
    return df


def sort_sessions(df):
    """
    Sort rows by session then by timestamp within each session.
    All rolling and diff operations done later depend on this order.
    Row N must always be 5 seconds after row N-1 within a session.
    """
    df = df.sort_values(
        ['session_id', 'timestamp']
    ).reset_index(drop=True)
    print("Sorted by session_id + timestamp")
    return df


def handle_missing(df):
    """
    Handle missing values within each session independently.

    Strategy:
      Forward fill — carry the last known sensor reading forward.
      This models sensor dropout: if a reading is missing, the
      last real value is the best estimate.

      Backward fill — for any gaps at the very start of a session
      where forward fill cannot reach.

    Never fill across session boundaries.
    """
    null_total = df.isnull().sum().sum()
    if null_total == 0:
        print("No missing values found")
        return df

    print(f"Found {null_total} missing values — filling per session...")
    df = df.groupby('session_id', group_keys=False).apply(
        lambda g: g.ffill().bfill()
    )
    remaining = df.isnull().sum().sum()
    print(f"Remaining after fill: {remaining}")
    return df


def apply_physical_clip(df):
    """
    Layer 1 outlier handling — physical hardware limits.

    These bounds come from device hardware specifications,
    not from the data. A CPU temperature reading of 200°C
    is a sensor error regardless of what the data says.
    Clipping keeps the row but corrects the impossible value.

    Applied to the full dataset — no train/test dependency
    because these are absolute physical constants.
    """
    clipped = 0
    for col, (lo, hi) in CLIP_RULES.items():
        if col in df.columns:
            bad     = ((df[col] < lo) | (df[col] > hi)).sum()
            df[col] = df[col].clip(lower=lo, upper=hi)
            clipped += bad

    print(f"Physical clip: corrected {clipped} values across raw signals")
    return df


def compute_iqr_bounds(df_train, features):
    """
    Compute IQR-based bounds from training data only.

    Formula:
      Q1          = 25th percentile of train column
      Q3          = 75th percentile of train column
      IQR         = Q3 - Q1
      lower_bound = Q1 - 1.5 × IQR
      upper_bound = Q3 + 1.5 × IQR

    These bounds are saved and reused on test data.
    Test data never influences the bounds calculation.
    This prevents statistical leakage from test → train.

    Returns dict: {feature_name: (lower_bound, upper_bound)}
    """
    bounds = {}
    for col in features:
        if col not in df_train.columns:
            continue
        Q1  = df_train[col].quantile(0.25)
        Q3  = df_train[col].quantile(0.75)
        IQR = Q3 - Q1
        lo  = Q1 - 1.5 * IQR
        hi  = Q3 + 1.5 * IQR
        bounds[col] = (round(lo, 4), round(hi, 4))

    return bounds


def apply_iqr_cap(df, bounds):
    """
    Layer 2 outlier handling — IQR cap on engineered features.

    Apply pre-computed bounds (from training data) to any dataset.
    Same function used for both train and test — only the bounds
    differ (they always come from train).

    Engineered features like cpu_temp_delta_per_sec can have
    statistical outliers (e.g. +8°C/sec from a glitch) that are
    within physical limits but far outside normal distribution.
    IQR catches these where physical clip cannot.
    """
    clipped = 0
    for col, (lo, hi) in bounds.items():
        if col in df.columns:
            bad     = ((df[col] < lo) | (df[col] > hi)).sum()
            df[col] = df[col].clip(lower=lo, upper=hi)
            clipped += bad

    return df, clipped


def encode_workload(df):
    """
    Encode workload_type string → integer.
    Tree models need numbers not strings.
    Original column kept for readability and debugging.

    Encoding:
      camera    → 0
      gaming    → 1
      idle      → 2
      streaming → 3
    """
    le = LabelEncoder()
    df['workload_encoded'] = le.fit_transform(df['workload_type'])
    mapping = dict(zip(le.classes_,
                       le.transform(le.classes_).tolist()))
    print(f"Encoded workload_type: {mapping}")
    return df, mapping


def get_train_test_sessions(df):
    """
    Return train and test session IDs based on TRAIN_SPLIT.
    Used here only to compute IQR bounds on train sessions.
    The actual full split for modeling is done in train scripts.
    """
    sessions   = df['session_id'].unique().tolist()
    n_train    = int(len(sessions) * TRAIN_SPLIT)
    train_sess = sessions[:n_train]
    return train_sess


def preprocess(df=None, save=True):
    """
    Run full preprocessing pipeline.

    Steps:
      1. Load raw data
      2. Sort by session + timestamp
      3. Handle missing values
      4. Physical clip on raw signals  (Layer 1)
      5. Encode workload type
      6. [IQR cap on engineered features applied later
          in feature_engineering.py after features exist]
    """
    print("\nPreprocessing")
    print("=" * 50)

    if df is None:
        df = load_raw()

    df = sort_sessions(df)
    df = handle_missing(df)
    df = apply_physical_clip(df)
    df, workload_map = encode_workload(df)

    print(f"\nOutput shape : {df.shape}")
    print(f"Columns      : {df.columns.tolist()}")

    if save:
        os.makedirs(DATA_PROCESSED, exist_ok=True)
        df.to_csv(PROCESSED_DATA_FILE, index=False)
        print(f"Saved → {PROCESSED_DATA_FILE}")

    return df


if __name__ == '__main__':
    preprocess()