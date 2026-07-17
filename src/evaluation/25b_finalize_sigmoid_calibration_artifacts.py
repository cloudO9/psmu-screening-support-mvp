from pathlib import Path
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "final_selected_model"
FINAL_ARTIFACT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_selected_model_artifacts"
CALIBRATION_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_calibration"


def main():
    config = json.loads((FINAL_MODEL_DIR / "final_calibration_config.json").read_text(encoding="utf-8"))
    selection = pd.read_csv(CALIBRATION_DIR / "00_validation_cv_method_selection.csv")
    selected = selection.loc[selection["selected"], "calibration_method"].tolist()

    if config.get("final_calibration_method") != "sigmoid" or selected != ["sigmoid"]:
        raise ValueError("Active calibration artefacts do not show validation-only sigmoid selection.")
    if config.get("final_test_role") != "evaluation_only_after_method_selection":
        raise ValueError("Final-test calibration role is not documented as evaluation only.")

    required = [
        FINAL_MODEL_DIR / "final_sigmoid_calibrator.json",
        FINAL_ARTIFACT_DIR / "04_validation_predictions_final_calibrated_sigmoid.csv",
        FINAL_ARTIFACT_DIR / "05_test_predictions_final_calibrated_sigmoid.csv",
        FINAL_ARTIFACT_DIR / "06_final_sigmoid_risk_band_summary.csv",
        FINAL_ARTIFACT_DIR / "07_final_calibration_method_comparison.csv",
        FINAL_ARTIFACT_DIR / "08_final_sigmoid_calibration_summary.txt",
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Final calibration artefacts are missing: {', '.join(missing)}")

    print("Final sigmoid calibration artefacts are internally consistent.")
    print("Method selection: validation-only repeated stratified cross-validation.")
    print("Final test role: evaluation only after sigmoid selection.")


if __name__ == "__main__":
    main()
