# =============================================================
#  src/explain.py
#  SHAP explainability for both models.
#
#  What is SHAP?
#    For every prediction, SHAP tells you how much each feature
#    pushed the prediction up or down from the average.
#    Positive SHAP = pushed toward throttle.
#    Negative SHAP = pushed away from throttle.
#
#  Research question answered here:
#    "Does rolling thermal history outperform instantaneous
#     temperature readings for throttle prediction?"
# =============================================================

import sys
import os
import numpy  as np
import pandas as pd
import shap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FEATURE_COLS, SHAP_SAMPLE_SIZE, RANDOM_SEED


def compute_shap(model, X, model_type='classifier', sample_size=None):
    """
    Compute SHAP values for a model on feature matrix X.
    Returns mean absolute SHAP per feature (global importance).
    """
    sample_size = sample_size or SHAP_SAMPLE_SIZE
    sample      = X.sample(
        n=min(sample_size, len(X)), random_state=RANDOM_SEED
    )

    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(sample)

    # LightGBM classifier returns [class0, class1]
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    mean_abs = pd.Series(
        np.abs(shap_vals).mean(axis=0),
        index=FEATURE_COLS
    ).sort_values(ascending=False)

    return explainer, shap_vals, mean_abs, sample


def print_shap_importance(mean_abs_shap, model_name, top_n=10):
    """Print SHAP feature importance table."""
    print(f"\nSHAP Feature Importance — {model_name} (top {top_n}):")
    for i, (feat, val) in enumerate(mean_abs_shap.head(top_n).items(), 1):
        bar = "█" * int(val / mean_abs_shap.max() * 25)
        print(f"  {i:>2}. {feat:<30} {val:.4f}  {bar}")


def research_finding(mean_abs_clf, mean_abs_reg):
    """
    Print the core research finding:
    Does temporal history beat instantaneous readings?
    """
    print("\n🔬 Research Finding:")
    top_clf = mean_abs_clf.index[0]
    top_reg = mean_abs_reg.index[0]

    print(f"  Top feature (Classifier) : {top_clf}")
    print(f"  Top feature (Regressor)  : {top_reg}")

    # Check if rolling/trend features rank above raw temp
    trend_rank_clf = list(mean_abs_clf.index).index('cpu_temp_trend_30s') + 1
    raw_rank_clf   = list(mean_abs_clf.index).index('cpu_temp_c') + 1

    print(f"\n  cpu_temp_trend_30s rank (Classifier): #{trend_rank_clf}")
    print(f"  cpu_temp_c         rank (Classifier): #{raw_rank_clf}")

    if trend_rank_clf < raw_rank_clf:
        print("\n  → Rolling thermal history OUTPERFORMS instantaneous temperature.")
        print("    Where temperature is HEADING matters more than where it IS.")
        print("    This is the core research contribution of this project.")
    else:
        print("\n  → Instantaneous temperature ranks higher than rolling trend.")
        print("    Consider tuning rolling window size for better performance.")