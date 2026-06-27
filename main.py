# =============================================================
#  main.py
#  Runs the complete project pipeline end to end.
#  One command: python main.py
# =============================================================

import os
import sys
import pickle
import random
import numpy  as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocess          import preprocess
from src.feature_engineering import engineer_features
from src.label_engineering   import create_labels
from src.train_classifier    import train as train_clf
from src.train_regressor     import train as train_reg
from src.evaluate            import (evaluate_classifier,
                                     evaluate_regressor,
                                     compare_baseline)
from src.explain             import (compute_shap,
                                     print_shap_importance,
                                     research_finding)
from config import (
    FEATURE_COLS, TARGET_CLF, TARGET_REG,
    CLF_MODEL_FILE, REG_MODEL_FILE, SCALER_FILE,
    FEATURES_DATA_FILE, TRAIN_SPLIT, RANDOM_SEED
)


if __name__ == '__main__':

    print("=" * 60)
    print("  CPU THERMAL THROTTLING PREDICTION — FULL PIPELINE")
    print("=" * 60)

    # ── Step 1: Preprocess ────────────────────────────────────
    # Clean raw CSV: sort, fill nulls, physical clip, encode
    df_clean = preprocess()

    # ── Step 2: Feature Engineering ──────────────────────────
    # Add 16 engineered features + IQR cap on derived signals
    df_features, iqr_bounds = engineer_features(df_clean)

    # ── Step 3: Label Engineering ─────────────────────────────
    # Add throttle_in_next_60s and seconds_to_throttle columns
    df_final = create_labels(df_features)

    # ── Step 4: Train Classifier (Model 1) ───────────────────
    print("\n" + "=" * 60)
    print("  STEP 4 — TRAIN MODEL 1 (CLASSIFIER)")
    print("=" * 60)
    (clf, scaler,
     df_train, df_test,
     X_train_clf, X_test_clf,
     y_train_clf, y_test_clf) = train_clf()

    # ── Step 5: Train Regressor (Model 2) ────────────────────
    print("\n" + "=" * 60)
    print("  STEP 5 — TRAIN MODEL 2 (REGRESSOR)")
    print("=" * 60)
    (reg,
     _, _,
     X_train_reg, X_test_reg,
     y_train_reg, y_test_reg) = train_reg()

    # ── Step 6: Evaluate Classifier ──────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 6 — EVALUATE MODEL 1")
    print("=" * 60)
    y_pred_proba = clf.predict_proba(X_test_clf)[:, 1]
    metrics_clf  = evaluate_classifier(y_test_clf, y_pred_proba)

    # ── Step 7: Evaluate Regressor ───────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 7 — EVALUATE MODEL 2")
    print("=" * 60)
    y_pred_reg  = np.clip(reg.predict(X_test_reg), 0, 120)
    metrics_reg = evaluate_regressor(y_test_reg, y_pred_reg)

    # ── Step 8: Baseline Comparison ──────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 8 — BASELINE COMPARISON")
    print("=" * 60)
    random.seed(RANDOM_SEED)
    sessions      = df_final['session_id'].unique().tolist()
    random.shuffle(sessions)
    test_sessions = sessions[int(len(sessions) * TRAIN_SPLIT):]
    cpu_temp_test = df_final[
        df_final['session_id'].isin(test_sessions)
    ]['cpu_temp_c'].values
    best_baseline = compare_baseline(y_test_clf, cpu_temp_test)

    # ── Step 9: SHAP Explainability ───────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 9 — SHAP EXPLAINABILITY")
    print("=" * 60)
    _, _, mean_shap_clf, _ = compute_shap(clf, X_test_clf, 'classifier')
    _, _, mean_shap_reg, _ = compute_shap(reg, X_test_reg, 'regressor')
    print_shap_importance(mean_shap_clf, 'Model 1 — Classifier')
    print_shap_importance(mean_shap_reg, 'Model 2 — Regressor')
    research_finding(mean_shap_clf, mean_shap_reg)

    # ── Step 10: Final Summary ────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    print(f"""
  Dataset rows      : {len(df_final):,}
  Features used     : {len(FEATURE_COLS)}
  Train sessions    : {int(len(sessions) * TRAIN_SPLIT)}
  Test  sessions    : {len(sessions) - int(len(sessions) * TRAIN_SPLIT)}

  Model 1 AUC-ROC   : {metrics_clf['auc']:.4f}
  Model 1 AP Score  : {metrics_clf['ap']:.4f}

  Model 2 MAE       : {metrics_reg['mae']:.2f} seconds
  Model 2 RMSE      : {metrics_reg['rmse']:.2f} seconds

  Baseline best F1  : {best_baseline['f1']:.4f}
    at threshold    : {best_baseline['threshold']}°C

  Saved models:
    {CLF_MODEL_FILE}
    {REG_MODEL_FILE}
    {SCALER_FILE}
    """)

    print("PIPELINE COMPLETE")
    print("=" * 60)