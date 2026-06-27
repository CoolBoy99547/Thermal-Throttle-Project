# =============================================================
#  src/train_classifier.py
#  Trains Model 1 — LightGBM Early Warning Classifier.
#
#  Predicts: Will throttling happen in the next 60 seconds?
#  Output  : 0 (safe) or 1 (throttle coming)
#
#  Why LightGBM?
#    Fastest gradient boosting on tabular sensor data.
#    Native class imbalance handling via scale_pos_weight.
#    Produces calibrated probability scores.
#    Built-in early stopping prevents overfitting.
#
#  Input  : data/features/thermal_final.csv
#  Output : models/lgbm_classifier.pkl
#           models/scaler.pkl
# =============================================================

import os
import sys
import pickle
import random
import numpy  as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics         import roc_auc_score, average_precision_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    FEATURES_DATA_FILE, CLF_MODEL_FILE, SCALER_FILE,
    MODELS_DIR, FEATURE_COLS, TARGET_CLF,
    LGBM_PARAMS, TRAIN_SPLIT, CV_FOLDS,
    EARLY_STOPPING, RANDOM_SEED
)


def load_data():
    df = pd.read_csv(FEATURES_DATA_FILE, parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} rows")
    return df


def split_sessions(df):
    """
    Session-based train/test split with shuffle.

    Sessions are shuffled before splitting so that throttling
    events are distributed across both train and test sets.
    Without shuffle, sessions in original order cluster all
    throttling events in the first 80%, leaving test with
    zero positive labels and making evaluation meaningless.

    Seed is fixed so the split is deterministic and identical
    across train_classifier.py, train_regressor.py, and main.py.
    """
    sessions = df['session_id'].unique().tolist()
    random.seed(RANDOM_SEED)
    random.shuffle(sessions)

    n_train    = int(len(sessions) * TRAIN_SPLIT)
    train_sess = sessions[:n_train]
    test_sess  = sessions[n_train:]

    df_train = df[df['session_id'].isin(train_sess)].copy()
    df_test  = df[df['session_id'].isin(test_sess)].copy()

    print(f"Train: {len(train_sess)} sessions, {len(df_train):,} rows")
    print(f"Test : {len(test_sess)} sessions, {len(df_test):,} rows")

    return df_train, df_test


def scale_features(df_train, df_test):
    """
    StandardScaler fitted ONLY on training data.
    Same scaler applied to test data.

    Why scale for tree models?
      Trees don't strictly need scaling. But scaling makes
      SHAP values comparable in magnitude across features,
      which improves explainability analysis.
    """
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train[FEATURE_COLS])
    X_test_scaled  = scaler.transform(df_test[FEATURE_COLS])

    X_train_scaled = pd.DataFrame(X_train_scaled, columns=FEATURE_COLS)
    X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=FEATURE_COLS)

    return X_train_scaled, X_test_scaled, scaler


def compute_class_weight(y_train):
    """
    Compute scale_pos_weight for LightGBM.
    = count(negatives) / count(positives)
    """
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    w   = neg / pos
    print(f"Class balance: 0={neg:,}  1={pos:,}  scale_pos_weight={w:.2f}")
    return w


def cross_validate(X_train, y_train, params):
    """
    TimeSeriesSplit cross-validation.

    Standard k-fold shuffles data randomly — wrong for time-series.
    TimeSeriesSplit always keeps validation data AFTER training data
    in time order, simulating real deployment conditions.
    """
    print(f"\nCross-validation ({CV_FOLDS} folds, TimeSeriesSplit)...")
    tscv     = TimeSeriesSplit(n_splits=CV_FOLDS)
    auc_list = []
    ap_list  = []

    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X_train), 1):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train[tr_idx],      y_train[val_idx]

        if y_val.sum() == 0:
            print(f"  Fold {fold}: skipped (no positive class in val)")
            continue

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set  = [(X_val, y_val)],
            callbacks = [
                lgb.early_stopping(EARLY_STOPPING, verbose=False),
                lgb.log_evaluation(-1)
            ]
        )

        proba = model.predict_proba(X_val)[:, 1]
        auc   = roc_auc_score(y_val, proba)
        ap    = average_precision_score(y_val, proba)
        auc_list.append(auc)
        ap_list.append(ap)
        print(f"  Fold {fold}: AUC={auc:.4f}  AP={ap:.4f}")

    print(f"  Mean AUC : {np.mean(auc_list):.4f} ± {np.std(auc_list):.4f}")
    print(f"  Mean AP  : {np.mean(ap_list):.4f}  ± {np.std(ap_list):.4f}")
    return np.mean(auc_list)


def train_final_model(X_train, y_train, params):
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

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        eval_set  = [(X_val_es, y_val_es)],
        callbacks = [
            lgb.early_stopping(EARLY_STOPPING, verbose=False),
            lgb.log_evaluation(-1)
        ]
    )
    print(f"Best iteration: {model.best_iteration_}")
    return model


def train(save=True):
    """Run full classifier training pipeline."""
    print("\nTraining Model 1 — LightGBM Classifier")
    print("=" * 50)

    df                       = load_data()
    df_train, df_test        = split_sessions(df)
    X_train, X_test, scaler  = scale_features(df_train, df_test)
    y_train                  = df_train[TARGET_CLF].values
    y_test                   = df_test[TARGET_CLF].values

    params = LGBM_PARAMS.copy()
    params['scale_pos_weight'] = compute_class_weight(y_train)

    cross_validate(X_train, y_train, params)

    print("\nTraining final model on full train set...")
    model = train_final_model(X_train, y_train, params)
    print("Training complete")

    if save:
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(CLF_MODEL_FILE, 'wb') as f:
            pickle.dump(model, f)
        with open(SCALER_FILE, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"Saved → {CLF_MODEL_FILE}")
        print(f"Saved → {SCALER_FILE}")

    return model, scaler, df_train, df_test, X_train, X_test, y_train, y_test


if __name__ == '__main__':
    train()