import sys
import os
import pickle
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import FEATURE_COLS

# Create ONNX output directory
ONNX_DIR = "onnx"
os.makedirs(ONNX_DIR, exist_ok=True)

# Load models
with open("models/lgbm_classifier.pkl", "rb") as f:
    clf_model = pickle.load(f)

with open("models/xgb_regressor.pkl", "rb") as f:
    reg_model = pickle.load(f)

N_FEATURES = len(FEATURE_COLS)

print(f"Model expects {N_FEATURES} features")
print(f"Feature order: {FEATURE_COLS}")

input_type = [
    ("input", FloatTensorType([None, N_FEATURES]))
]

# -------------------------
# LightGBM -> ONNX
# -------------------------
onnx_clf = onnxmltools.convert_lightgbm(
    clf_model,
    initial_types=input_type
)

clf_path = os.path.join(ONNX_DIR, "lgbm_classifier.onnx")
onnxmltools.utils.save_model(onnx_clf, clf_path)

print(f"Saved {clf_path}")

# -------------------------
# XGBoost -> ONNX
# -------------------------
try:
    booster = reg_model.get_booster()
    booster.feature_names = [f"f{i}" for i in range(N_FEATURES)]
except Exception as e:
    print(f"Warning: Could not rename feature names: {e}")

onnx_reg = onnxmltools.convert_xgboost(
    reg_model,
    initial_types=input_type
)

reg_path = os.path.join(ONNX_DIR, "xgb_regressor.onnx")
onnxmltools.utils.save_model(onnx_reg, reg_path)

print(f"Saved {reg_path}")

# -------------------------
# File sizes
# -------------------------
clf_size = os.path.getsize(clf_path) / 1024
reg_size = os.path.getsize(reg_path) / 1024

print(f"Classifier size: {clf_size:.1f} KB")
print(f"Regressor size : {reg_size:.1f} KB")