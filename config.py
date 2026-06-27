# =============================================================
#  config.py
#  Central configuration file for the entire project.
#  All constants, paths, and hyperparameters live here.
#  Change values here — they apply everywhere automatically.
# =============================================================

import os

# -------------------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------------------

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))

DATA_RAW        = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROCESSED  = os.path.join(BASE_DIR, 'data', 'processed')
DATA_FEATURES   = os.path.join(BASE_DIR, 'data', 'features')
MODELS_DIR      = os.path.join(BASE_DIR, 'models')
OUTPUTS_PLOTS   = os.path.join(BASE_DIR, 'outputs', 'plots')
OUTPUTS_RESULTS = os.path.join(BASE_DIR, 'outputs', 'results')
OUTPUTS_REPORTS = os.path.join(BASE_DIR, 'outputs', 'reports')

# File names
RAW_DATA_FILE       = os.path.join(DATA_RAW,       'thermal_dataset_50k.csv')
PROCESSED_DATA_FILE = os.path.join(DATA_PROCESSED, 'thermal_cleaned.csv')
FEATURES_DATA_FILE  = os.path.join(DATA_FEATURES,  'thermal_final.csv')
CLF_MODEL_FILE      = os.path.join(MODELS_DIR,     'lgbm_classifier.pkl')
REG_MODEL_FILE      = os.path.join(MODELS_DIR,     'xgb_regressor.pkl')
SCALER_FILE         = os.path.join(MODELS_DIR,     'scaler.pkl')

# -------------------------------------------------------------
# DATASET GENERATION
# -------------------------------------------------------------

RANDOM_SEED      = 42
MAX_FREQ_MHZ     = 2800      # maximum CPU frequency in MHz
THROTTLE_TEMP_C  = 78.0      # kernel throttle threshold in Celsius
AMBIENT_TEMP_C   = 38.0      # device resting temperature

# Number of sessions per workload type
SESSION_PLAN = {
    'gaming'   : 55,
    'streaming': 45,
    'camera'   : 30,
    'idle'     : 10,
}

SESSION_DURATION_MIN = 30    # each session is 30 minutes
SAMPLE_INTERVAL_SEC  = 5     # one row every 5 seconds

# Workload thermal profiles
# heat_rate  = how fast temp rises at full utilization
# cool_rate  = how fast temp drops per degree above ambient
# gpu_ratio  = gpu_util relative to cpu_util
WORKLOAD_PROFILES = {
    'gaming': {
        'util_mean' : 82,
        'util_std'  : 8,
        'heat_rate' : 0.55,
        'cool_rate' : 0.006,
        'gpu_ratio' : 0.92,
        'mem_mean'  : 68,
        'io_read'   : 15,
        'io_write'  : 12,
        'wakelock'  : 4,
    },
    'streaming': {
        'util_mean' : 52,
        'util_std'  : 7,
        'heat_rate' : 0.28,
        'cool_rate' : 0.006,
        'gpu_ratio' : 0.55,
        'mem_mean'  : 55,
        'io_read'   : 22,
        'io_write'  : 4,
        'wakelock'  : 2,
    },
    'camera': {
        'util_mean' : 74,
        'util_std'  : 10,
        'heat_rate' : 0.45,
        'cool_rate' : 0.006,
        'gpu_ratio' : 0.80,
        'mem_mean'  : 62,
        'io_read'   : 8,
        'io_write'  : 28,
        'wakelock'  : 5,
    },
    'idle': {
        'util_mean' : 9,
        'util_std'  : 3,
        'heat_rate' : 0.04,
        'cool_rate' : 0.008,
        'gpu_ratio' : 0.10,
        'mem_mean'  : 32,
        'io_read'   : 2,
        'io_write'  : 1,
        'wakelock'  : 1,
    },
}

# -------------------------------------------------------------
# PREPROCESSING
# -------------------------------------------------------------

# Hard physical limits per column — values outside = sensor error
CLIP_RULES = {
    'cpu_temp_c'      : (30.0,   95.0),
    'gpu_temp_c'      : (28.0,   92.0),
    'battery_temp_c'  : (25.0,   45.0),
    'cpu0_freq_mhz'   : (300.0,  2800.0),
    'cpu1_freq_mhz'   : (300.0,  2800.0),
    'cpu0_util_pct'   : (0.0,    100.0),
    'cpu1_util_pct'   : (0.0,    100.0),
    'gpu_util_pct'    : (0.0,    100.0),
    'mem_pressure_pct': (0.0,    100.0),
    'io_read_mbps'    : (0.0,    500.0),
    'io_write_mbps'   : (0.0,    500.0),
    'wakelock_count'  : (0,      20),
}

# -------------------------------------------------------------
# LABEL ENGINEERING
# -------------------------------------------------------------

HORIZON_SECONDS  = 60     # Model 1: look 60 seconds ahead
MAX_REG_SECONDS  = 120    # Model 2: cap regression target at 120s

# -------------------------------------------------------------
# FEATURES
# -------------------------------------------------------------

# Raw features from device signals
RAW_FEATURES = [
    'cpu_temp_c', 'gpu_temp_c', 'battery_temp_c',
    'cpu0_freq_mhz', 'cpu1_freq_mhz',
    'cpu0_util_pct', 'cpu1_util_pct',
    'gpu_util_pct',
    'mem_pressure_pct', 'mem_used_mb',
    'io_read_mbps', 'io_write_mbps',
    'wakelock_count',
]

# Engineered features added in feature_engineering.py
ENGINEERED_FEATURES = [
    'cpu_temp_delta_per_sec',
    'gpu_temp_delta_per_sec',
    'cpu_temp_acceleration',
    'cpu_temp_trend_30s',
    'cpu_temp_trend_60s',
    'cpu_temp_max_30s',
    'freq_saturated',
    'freq_headroom_mhz',
    'freq_drop',
    'thermal_load_score',
    'thermal_load_trend_30s',
    'cpu_util_headroom',
    'avg_cpu_util',
    'cpu_util_trend_30s',
    'cpu_temp_above_trend',
    'in_danger_zone',
    'workload_encoded',
]

# All features used for model training
FEATURE_COLS = RAW_FEATURES + ENGINEERED_FEATURES

# Target column names
TARGET_CLF = 'throttle_in_next_60s'   # Model 1
TARGET_REG = 'seconds_to_throttle'    # Model 2

# -------------------------------------------------------------
# TRAIN / TEST SPLIT
# -------------------------------------------------------------

TRAIN_SPLIT = 0.80     # 80% sessions for training, 20% for test

# -------------------------------------------------------------
# MODEL 1 — LIGHTGBM CLASSIFIER HYPERPARAMETERS
# -------------------------------------------------------------

LGBM_PARAMS = {
    'n_estimators'      : 500,
    'learning_rate'     : 0.05,
    'max_depth'         : 6,
    'num_leaves'        : 31,
    'min_child_samples' : 20,
    'subsample'         : 0.8,
    'colsample_bytree'  : 0.8,
    'reg_alpha'         : 0.1,
    'reg_lambda'        : 0.1,
    'random_state'      : RANDOM_SEED,
    'verbose'           : -1,
    'n_jobs'            : -1,
    # scale_pos_weight computed dynamically from data
}

CLF_THRESHOLD      = 0.50    # probability threshold for classification
EARLY_STOPPING     = 50      # stop if no improvement for 50 rounds
CV_FOLDS           = 5       # TimeSeriesSplit folds

# -------------------------------------------------------------
# MODEL 2 — XGBOOST REGRESSOR HYPERPARAMETERS
# -------------------------------------------------------------

XGB_PARAMS = {
    'n_estimators'      : 500,
    'learning_rate'     : 0.05,
    'max_depth'         : 5,
    'min_child_weight'  : 10,
    'subsample'         : 0.8,
    'colsample_bytree'  : 0.8,
    'reg_alpha'         : 0.1,
    'reg_lambda'        : 1.0,
    'objective'         : 'reg:squarederror',
    'random_state'      : RANDOM_SEED,
    'verbosity'         : 0,
    'n_jobs'            : -1,
}

# -------------------------------------------------------------
# SHAP
# -------------------------------------------------------------

SHAP_SAMPLE_SIZE = 1000    # rows to compute SHAP on (speed vs accuracy)