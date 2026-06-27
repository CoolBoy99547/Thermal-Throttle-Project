# =============================================================
#  src/train_regressor.py
#  Trains Model 2 — XGBoost Time-to-Throttle Regressor.
#
#  Predicts: How many seconds until throttling occurs?
#  Output  : continuous value 0–120 seconds
#
#  Why XGBoost?
#    Robust on tabular regression tasks.
#    Handles the non-linear relationship between
#    thermal signals and time-to-throttle well.
#    Built-in regularization prevents overfitting.
#
#  Training strategy:
#    Train on ALL rows (safe and throttle).
#    Safe rows (label=120) teach the model what calm looks like.
#    Throttle rows (label=0) teach what critical looks like.
#
#  Input  : data/features/thermal_final.csv
#  Output : models/xgb_regressor.pkl
# =============================================================

import os
import sys
import pickle
import random
import numpy  as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics         import mean_absolute_error, mean_squared_error

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    FEATURES_DATA_FILE, REG_MODEL_FILE, SCALER_FILE,
    MODELS_DIR, FEATURE_COLS, TARGET_REG,
    XGB_PARAMS, TRAIN_SPLIT, CV_FOLDS,
    EARLY_STOPPING, RANDOM_SEED
)


def load_data_and_scaler():
    df = pd.read_csv(FEATURES_DATA_FILE, parse_dates=['timestamp'])
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    print(f"Loaded {len(df):,} rows and scaler")
    return df, scaler


def split_sessions(df):
    """
    Session-based train/test split with shuffle.

    Uses identical seed and shuffle logic as train_classifier.py
    so both models operate on exactly the same train/test rows.
    """
    sessions = df['session_id'].unique().tolist()
    random.seed(RANDOM_SEED)
    random.shuffle(sessions)

    n_train    = int(len(sessions) * TRAIN_SPLIT)
    train_sess = sessions[:n_train]
    test_sess  = sessions[n_train:]

    df_train = df[df['session_id'].isin(train_sess)].copy()
    df_test  = df[df['session_id'].isin(test_sess)].copy()

    print(f"Train: {len(df_train):,} rows  |  Test: {len(df_test):,} rows")
    return df_train, df_test


def cross_validate(X_train, y_train):
    """
    TimeSeriesSplit cross-validation for the regressor.
    Reports MAE and RMSE per fold.
    """
    print(f"\nCross-validation ({CV_FOLDS} folds, TimeSeriesSplit)...")
    tscv      = TimeSeriesSplit(n_splits=CV_FOLDS)
    mae_list  = []
    rmse_list = []

    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X_train), 1):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train[tr_idx],      y_train[val_idx]

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(
            X_tr, y_tr,
            eval_set = [(X_val, y_val)],
            verbose  = False
        )

        pred = np.clip(model.predict(X_val), 0, 120)
        mae  = mean_absolute_error(y_val, pred)
        rmse = np.sqrt(mean_squared_error(y_val, pred))
        mae_list.append(mae)
        rmse_list.append(rmse)
        print(f"  Fold {fold}: MAE={mae:.2f}s  RMSE={rmse:.2f}s")

    print(f"  Mean MAE  : {np.mean(mae_list):.2f}s ± {np.std(mae_list):.2f}s")
    print(f"  Mean RMSE : {np.mean(rmse_list):.2f}s ± {np.std(rmse_list):.2f}s")
    return np.mean(mae_list)


def train_final_model(X_train, y_train):
    """
    Train final model on full training set.
    Use last 10% of training rows as internal validation
    for early stopping only — not for evaluation.
    """
    cutoff   = int(len(X_train) * 0.90)
    X_tr     = X_train.iloc[:cutoff]
    X_val_es = X_train.iloc[cutoff:]
    y_tr     = y_train[:cutoff]
    y_val_es = y_train[cutoff:]

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set = [(X_val_es, y_val_es)],
        verbose  = False
    )
    try:
        print(f"Best iteration: {model.best_iteration}")
    except AttributeError:
        print("Best iteration: N/A (no early stopping on final model)")
    return model


def train(save=True):
    """Run full regressor training pipeline."""
    print("\nTraining Model 2 — XGBoost Regressor")
    print("=" * 50)

    df, scaler        = load_data_and_scaler()
    df_train, df_test = split_sessions(df)

    X_train = pd.DataFrame(
        scaler.transform(df_train[FEATURE_COLS]), columns=FEATURE_COLS
    )
    X_test  = pd.DataFrame(
        scaler.transform(df_test[FEATURE_COLS]),  columns=FEATURE_COLS
    )

    y_train = df_train[TARGET_REG].values
    y_test  = df_test[TARGET_REG].values

    cross_validate(X_train, y_train)

    print("\nTraining final model on full train set...")
    model = train_final_model(X_train, y_train)
    print("Training complete")

    if save:
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(REG_MODEL_FILE, 'wb') as f:
            pickle.dump(model, f)
        print(f"Saved → {REG_MODEL_FILE}")

    return model, df_train, df_test, X_train, X_test, y_train, y_test


if __name__ == '__main__':
    train()