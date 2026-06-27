import sys
import os
import pickle
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import FEATURE_COLS

# Create artifacts directory
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# Load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Validate feature count
assert len(scaler.mean_) == len(FEATURE_COLS), (
    f"Mismatch: scaler has {len(scaler.mean_)} features, "
    f"FEATURE_COLS has {len(FEATURE_COLS)}"
)

# Export scaler parameters
scaler_export = {
    "feature_names": FEATURE_COLS,
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist()
}

# Save scaler.json inside artifacts folder
scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.json")

with open(scaler_path, "w") as f:
    json.dump(scaler_export, f, indent=2)

print(f"Saved {scaler_path} with {len(FEATURE_COLS)} features")

# Load and copy IQR bounds into artifacts folder
with open("data/features/iqr_bounds.json", "r") as f:
    bounds = json.load(f)

iqr_path = os.path.join(ARTIFACTS_DIR, "iqr_bounds.json")

with open(iqr_path, "w") as f:
    json.dump(bounds, f, indent=2)

print(f"Saved {iqr_path} with {len(bounds)} features")