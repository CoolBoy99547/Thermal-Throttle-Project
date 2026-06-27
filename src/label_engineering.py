# =============================================================
#  src/label_engineering.py
#  Creates the two target labels for Model 1 and Model 2.
#
#  Model 1 target: throttle_in_next_60s
#    Binary. Will ANY throttle happen in next 60 seconds?
#    0 = no throttle coming
#    1 = throttle is coming
#
#  Model 2 target: seconds_to_throttle
#    Continuous. How many seconds until next throttle event?
#    0   = throttling right now
#    120 = no throttle within 120 seconds (capped)
#
#  Critical rule:
#    Labels are computed WITHIN each session only.
#    We never look across session boundaries.
#    Row 360 of session_001 cannot "see" row 1 of session_002.
#
#  Input  : data/features/thermal_features.csv
#  Output : data/features/thermal_final.csv
# =============================================================

import os
import sys
import numpy  as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_FEATURES, FEATURES_DATA_FILE,
    HORIZON_SECONDS, MAX_REG_SECONDS, SAMPLE_INTERVAL_SEC
)


def create_classification_label(df, horizon_sec=None):
    """
    Model 1 target: throttle_in_next_60s

    For every row, look forward horizon_sec seconds within the
    same session. If ANY throttle_event = 1 exists in that
    window, label = 1. Otherwise label = 0.

    Example:
      Row i at 10:00:00, horizon = 60 seconds
      Look at rows i+1 to i+12 (12 steps × 5 sec = 60 sec)
      If any of those rows has throttle_event = 1 → label = 1
    """
    horizon_sec = horizon_sec or HORIZON_SECONDS
    steps       = horizon_sec // SAMPLE_INTERVAL_SEC   # 60/5 = 12

    labels = []
    for session_id, grp in df.groupby('session_id'):
        n            = len(grp)
        throttle_arr = grp['throttle_event'].values

        for i in range(n):
            end_idx      = min(i + steps + 1, n)
            future       = throttle_arr[i+1 : end_idx]
            labels.append(1 if future.sum() > 0 else 0)

    df = df.copy()
    df['throttle_in_next_60s'] = labels
    return df


def create_regression_label(df, max_sec=None):
    """
    Model 2 target: seconds_to_throttle

    For every row, find the nearest future throttle event
    within the same session and compute distance in seconds.

    Capped at max_sec (120s) when no throttle is in range.

    Example:
      Row i = index 100
      Next throttle at index 108
      Steps away = 108 - 100 = 8
      Seconds    = 8 × 5 = 40 seconds → label = 40

      If row IS a throttle event → label = 0
      If no throttle ahead        → label = 120 (capped)
    """
    max_sec = max_sec or MAX_REG_SECONDS

    labels = []
    for session_id, grp in df.groupby('session_id'):
        n                  = len(grp)
        throttle_arr       = grp['throttle_event'].values
        throttle_positions = np.where(throttle_arr == 1)[0]

        for i in range(n):
            if throttle_arr[i] == 1:
                # This row IS the throttle event
                labels.append(0)
            else:
                # Find nearest future throttle in this session
                future = throttle_positions[throttle_positions > i]
                if len(future) > 0:
                    steps_away   = future[0] - i
                    seconds_away = steps_away * SAMPLE_INTERVAL_SEC
                    labels.append(int(min(seconds_away, max_sec)))
                else:
                    # No throttle ahead in this session
                    labels.append(int(max_sec))

    df = df.copy()
    df['seconds_to_throttle'] = labels
    return df


def validate_labels(df):
    """
    Sanity checks to make sure labels are correct.
    Raises AssertionError immediately if something is wrong.
    """
    # All throttle rows must have seconds_to_throttle = 0
    throttle_rows = df[df['throttle_event'] == 1]['seconds_to_throttle']
    assert (throttle_rows == 0).all(), \
        f"ERROR: {(throttle_rows != 0).sum()} throttle rows have non-zero seconds_to_throttle"

    # No negative values in regression target
    assert (df['seconds_to_throttle'] >= 0).all(), \
        "ERROR: negative values in seconds_to_throttle"

    # Classification label must be binary
    assert set(df['throttle_in_next_60s'].unique()).issubset({0, 1}), \
        "ERROR: non-binary values in throttle_in_next_60s"

    # If seconds_to_throttle < 60, classification label must be 1
    should_warn = (df['seconds_to_throttle'] < 60) & (df['throttle_event'] == 0)
    mismatch    = (should_warn & (df['throttle_in_next_60s'] == 0)).sum()
    assert mismatch == 0, \
        f"ERROR: {mismatch} rows have seconds_to_throttle<60 but warning=0"

    print("All label sanity checks passed")


def create_labels(df=None, save=True):
    """
    Run full label engineering pipeline.
    If df not passed, loads from features file.
    """
    print("\nLabel Engineering...")
    print("=" * 50)

    if df is None:
        feature_path = os.path.join(DATA_FEATURES, 'thermal_features.csv')
        df = pd.read_csv(feature_path, parse_dates=['timestamp'])
        print(f"Loaded {len(df):,} rows")

    print("Creating Model 1 label (throttle_in_next_60s)...")
    df = create_classification_label(df)

    print("Creating Model 2 label (seconds_to_throttle)...")
    df = create_regression_label(df)

    validate_labels(df)

    # Summary
    clf_pos = df['throttle_in_next_60s'].sum()
    clf_neg = (df['throttle_in_next_60s'] == 0).sum()
    print(f"\nModel 1 — throttle_in_next_60s:")
    print(f"  Class 1 (warning) : {clf_pos:>6,}  ({clf_pos/len(df)*100:.1f}%)")
    print(f"  Class 0 (safe)    : {clf_neg:>6,}  ({clf_neg/len(df)*100:.1f}%)")

    print(f"\nModel 2 — seconds_to_throttle:")
    print(f"  Min    : {df['seconds_to_throttle'].min()}s")
    print(f"  Max    : {df['seconds_to_throttle'].max()}s")
    print(f"  Mean   : {df['seconds_to_throttle'].mean():.1f}s")
    print(f"  Capped : {(df['seconds_to_throttle']==MAX_REG_SECONDS).sum():,} rows")

    if save:
        os.makedirs(DATA_FEATURES, exist_ok=True)
        df.to_csv(FEATURES_DATA_FILE, index=False)
        print(f"\nSaved → {FEATURES_DATA_FILE}")

    return df


if __name__ == '__main__':
    create_labels()