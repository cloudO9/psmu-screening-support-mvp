from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "final_selected_model"
MODEL_PATH = FINAL_MODEL_DIR / "final_selected_catboost_model.cbm"
FEATURE_LIST_PATH = FINAL_MODEL_DIR / "final_selected_feature_list.csv"
MODEL_METADATA_PATH = FINAL_MODEL_DIR / "final_model_metadata.json"
THRESHOLD_CONFIG_PATH = FINAL_MODEL_DIR / "final_threshold_config.json"
CALIBRATION_CONFIG_PATH = FINAL_MODEL_DIR / "final_calibration_config.json"
SIGMOID_CALIBRATOR_PATH = FINAL_MODEL_DIR / "final_sigmoid_calibrator.json"
MODEL_LOCK_PATH = PROJECT_ROOT / "config" / "final_model_lock.json"

FORBIDDEN_INPUTS = {
    "FB1",
    "FB2",
    "FB3",
    "FB4",
    "FB5",
    "FB6",
    "bsmas_total",
    "target_at_risk",
    "source_row_id",
}
