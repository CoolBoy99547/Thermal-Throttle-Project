# =============================================================
#  src/pipeline.py
#  Two-stage inference pipeline.
#  This is what runs on the device every 5 seconds.
#
#  Stage 1: Is throttling coming in 60s?   (Classifier)
#  Stage 2: Exactly how many seconds?      (Regressor)
#  Stage 3: What action should we take?
# =============================================================

import os
import sys
import pickle
import numpy  as np
import pandas as pd
import shap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CLF_MODEL_FILE, REG_MODEL_FILE, SCALER_FILE,
    FEATURE_COLS, CLF_THRESHOLD
)


def load_models():
    """Load all saved artifacts from disk."""
    with open(CLF_MODEL_FILE, 'rb') as f:
        clf = pickle.load(f)
    with open(REG_MODEL_FILE, 'rb') as f:
        reg = pickle.load(f)
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    return clf, reg, scaler


def get_action(seconds, top_reason):
    """
    Map seconds-to-throttle to a concrete system action.
    More urgency = more aggressive intervention.
    """
    if   seconds > 30: return 1, "Freeze background tasks + reduce brightness"
    elif seconds > 15: return 2, "Cap CPU 2200MHz + limit GPU to 45fps"
    elif seconds > 5:  return 3, "Hard drop CPU→1800MHz + kill bg apps"
    else:              return 4, "Emergency thermal mitigation + notify user"


class ThermalPipeline:
    """
    Two-stage inference pipeline.
    Instantiate once, call predict() every 5 seconds.
    """

    def __init__(self):
        self.clf, self.reg, self.scaler = load_models()
        self.clf_explainer = shap.TreeExplainer(self.clf)
        print("Pipeline loaded and ready")

    def predict(self, features, threshold=None):
        """
        Run full two-stage prediction on one 5-second snapshot.

        Parameters:
            features  : dict or pd.Series with all FEATURE_COLS
            threshold : probability cutoff (default from config)

        Returns:
            dict with full prediction output
        """
        threshold = threshold or CLF_THRESHOLD

        # Prepare input
        row    = pd.DataFrame([features])[FEATURE_COLS]
        scaled = pd.DataFrame(
            self.scaler.transform(row), columns=FEATURE_COLS
        )

        # Stage 1: Classification
        prob    = float(self.clf.predict_proba(scaled)[0][1])
        warning = int(prob >= threshold)

        if   prob < 0.40: risk = "LOW"
        elif prob < 0.70: risk = "MEDIUM"
        else:             risk = "HIGH"

        # Stage 2: Regression + Action (only if warning)
        if warning == 1:
            secs = float(np.clip(self.reg.predict(scaled)[0], 0, 120))

            # SHAP — why this prediction?
            sv       = self.clf_explainer.shap_values(scaled)
            sv_row   = sv[1][0] if isinstance(sv, list) else sv[0]
            top_feat = FEATURE_COLS[np.argmax(np.abs(sv_row))]

            level, action = get_action(secs, top_feat)
        else:
            secs     = 120.0
            top_feat = "N/A"
            level    = 0
            action   = "No action needed"

        return {
            'throttle_prob'      : round(prob, 3),
            'risk_level'         : risk,
            'warning'            : warning,
            'seconds_to_throttle': round(secs, 1),
            'top_reason'         : top_feat,
            'action_level'       : level,
            'action'             : action,
        }