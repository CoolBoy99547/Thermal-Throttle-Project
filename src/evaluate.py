# =============================================================
#  src/evaluate.py
#  Evaluation functions for both models.
#  Also includes rule-based baseline comparison.
# =============================================================

import sys
import os
import numpy  as np
import pandas as pd
from sklearn.metrics import (
    classification_report, roc_auc_score,
    average_precision_score, confusion_matrix,
    mean_absolute_error, mean_squared_error
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLF_THRESHOLD


def evaluate_classifier(y_true, y_pred_proba, threshold=None):
    """Print full classifier evaluation."""
    threshold  = threshold or CLF_THRESHOLD
    y_pred     = (y_pred_proba >= threshold).astype(int)

    print(classification_report(
    y_true, y_pred,
    labels=[0, 1],
    target_names=['Safe', 'Warning'],
    zero_division=0
    ))

    auc = roc_auc_score(y_true, y_pred_proba)
    ap  = average_precision_score(y_true, y_pred_proba)
    print(f"AUC-ROC            : {auc:.4f}")
    print(f"Average Precision  : {ap:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])   # ← add labels=[0, 1]
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion Matrix:")
    print(f"  True  Negatives (correct safe)   : {tn:>6,}")
    print(f"  False Positives (false alarms)   : {fp:>6,}")
    print(f"  False Negatives (missed warnings): {fn:>6,}  ← want LOW")
    print(f"  True  Positives (caught warnings): {tp:>6,}  ← want HIGH")

    return {'auc': auc, 'ap': ap, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}


def evaluate_regressor(y_true, y_pred):
    """Print full regressor evaluation."""
    y_pred = np.clip(y_pred, 0, 120)
    mae    = mean_absolute_error(y_true, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_true, y_pred))
    med_ae = np.median(np.abs(y_true - y_pred))

    print(f"MAE  (Mean Absolute Error)   : {mae:.2f} seconds")
    print(f"RMSE (Root Mean Sq Error)    : {rmse:.2f} seconds")
    print(f"Median Absolute Error        : {med_ae:.2f} seconds")

    for tol in [10, 15, 20, 30]:
        pct = np.mean(np.abs(y_true - y_pred) <= tol) * 100
        print(f"Within ±{tol:>2}s               : {pct:.1f}%")

    near_mask = y_true <= 30
    if near_mask.sum() > 0:
        near_mae = mean_absolute_error(y_true[near_mask], y_pred[near_mask])
        print(f"MAE on ≤30s rows (critical)  : {near_mae:.2f} seconds")

    return {'mae': mae, 'rmse': rmse, 'med_ae': med_ae}


def compare_baseline(y_true_clf, cpu_temp_test):
    """
    Compare ML model against simple rule-based baseline.
    Baseline: predict throttle warning if cpu_temp > threshold.
    Tests multiple thresholds and reports best result.
    """
    print("\nRule-based baseline (cpu_temp > threshold):")
    print(f"  {'Threshold':>10}  {'Precision':>10}  "
          f"{'Recall':>8}  {'F1':>6}")
    print(f"  {'-'*45}")

    best = {'f1': 0, 'threshold': 0,
            'precision': 0, 'recall': 0}

    for t in [65, 68, 70, 72, 74, 75, 76]:
        pred = (cpu_temp_test > t).astype(int)
        tp   = ((pred == 1) & (y_true_clf == 1)).sum()
        fp   = ((pred == 1) & (y_true_clf == 0)).sum()
        fn   = ((pred == 0) & (y_true_clf == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-9)

        marker = " ← best" if f1 > best['f1'] else ""
        print(f"  {t:>9}°C  {prec:>10.3f}  {rec:>8.3f}  {f1:>6.3f}{marker}")

        if f1 > best['f1']:
            best.update({'f1': f1, 'threshold': t,
                         'precision': prec, 'recall': rec})

    return best