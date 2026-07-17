import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from src.backend.model_lock_verification import verify_locked_artifacts


ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "config" / "final_model_lock.json"


def main():
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    hash_result = verify_locked_artifacts(lock, ROOT)
    active_model = lock["active_final_model"]
    model_path = ROOT / active_model["model_load_source"]
    feature_path = ROOT / active_model["feature_list_load_source"]

    feature_df = pd.read_csv(feature_path)
    feature_column = "feature_name" if "feature_name" in feature_df.columns else "feature"
    features = feature_df[feature_column].astype(str).tolist()

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    if model.feature_names_ != features:
        raise ValueError("Model feature order does not match the verified feature list.")
    if lock.get("required_model_feature_order") != features:
        raise ValueError("Model-lock feature order does not match the verified feature list.")

    forbidden = set(lock["forbidden_model_features_and_frontend_inputs"])
    overlap = sorted(forbidden.intersection(features))
    if overlap:
        raise ValueError(f"Forbidden leakage features found in model feature list: {overlap}")

    result = {
        "lock_status": lock["lock_status"],
        "model_label": active_model["model_label"],
        "feature_count": len(features),
        "locked_artifact_hashes_verified": hash_result["verified_artifact_count"],
        "model_feature_order_verified": True,
        "forbidden_feature_overlap": overlap,
        "ready_for_backend_integration": True,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
