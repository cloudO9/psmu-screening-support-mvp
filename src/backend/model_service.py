from typing import Dict, List, Optional, Tuple
import json
import math

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .config import (
    CALIBRATION_CONFIG_PATH,
    FEATURE_LIST_PATH,
    FORBIDDEN_INPUTS,
    MODEL_LOCK_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    SIGMOID_CALIBRATOR_PATH,
    THRESHOLD_CONFIG_PATH,
)
from .feature_builder import build_model_features
from .model_lock_verification import verify_locked_artifacts
from .risk_messages import assign_risk_band, build_non_diagnostic_message
from .schemas import ExplanationFeature, PredictionRequest, PredictionResponse


EXPLANATION_FAILURE_WARNING = (
    "Feature-level explanations were unavailable for this result. "
    "The screening output was still produced, but the empty explanation list must not be interpreted as evidence that no features contributed."
)


class ModelService:
    def __init__(self):
        self.model_version = "final_tuned_catboost_run22"
        self.model_lock = self._load_json(MODEL_LOCK_PATH)
        self.lock_verification = verify_locked_artifacts(self.model_lock, PROJECT_ROOT)

        self.model = CatBoostClassifier()
        self.model.load_model(str(MODEL_PATH))
        self.feature_order = self._load_feature_order()
        self.threshold_config = self._load_json(THRESHOLD_CONFIG_PATH)
        self.calibration_config = self._load_json(CALIBRATION_CONFIG_PATH)
        self.sigmoid_calibrator = self._load_json(SIGMOID_CALIBRATOR_PATH)
        self.screening_threshold = float(self.threshold_config.get("primary_screening_threshold", 0.30))
        self._validate_lock()

    def _load_json(self, path) -> Dict:
        if not path.exists():
            raise FileNotFoundError("A required verified backend artefact could not be loaded.")
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def _load_feature_order(self) -> List[str]:
        if not FEATURE_LIST_PATH.exists():
            raise FileNotFoundError("The verified feature list could not be loaded.")
        df = pd.read_csv(FEATURE_LIST_PATH)
        if "feature" in df.columns:
            features = df["feature"].astype(str).tolist()
        elif "feature_name" in df.columns:
            features = df["feature_name"].astype(str).tolist()
        else:
            features = df.iloc[:, 0].astype(str).tolist()
        return features

    def _validate_lock(self) -> None:
        active_model = self.model_lock.get("active_final_model", {})
        if active_model.get("model_label") != self.model_version:
            raise ValueError("The verified model-lock label does not match the backend model label.")

        model_features = self.model.feature_names_
        if len(self.feature_order) != 38:
            raise ValueError(f"Expected 38 locked features, found {len(self.feature_order)}")
        if list(model_features) != list(self.feature_order):
            raise ValueError("CatBoost model feature order does not match the verified feature list.")
        if self.model_lock.get("required_model_feature_order") != self.feature_order:
            raise ValueError("Model-lock feature order does not match the verified feature list.")
        leaked = sorted(set(self.feature_order).intersection(FORBIDDEN_INPUTS))
        if leaked:
            raise ValueError(f"Forbidden leakage features found in final model feature list: {leaked}")

        lock_threshold = float(
            self.model_lock.get("thresholding", {}).get(
                "binary_screening_threshold_raw_probability", -1
            )
        )
        if not math.isclose(lock_threshold, self.screening_threshold, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Verified threshold configuration does not match the model lock.")

        lock_calibration = self.model_lock.get("calibration_and_risk_display", {}).get(
            "calibration_method"
        )
        if lock_calibration != self.calibration_config.get("final_calibration_method"):
            raise ValueError("Verified calibration configuration does not match the model lock.")

    def calibrate_probability(self, raw_probability: float) -> float:
        intercept = float(self.sigmoid_calibrator["intercept"])
        coefficient = float(self.sigmoid_calibrator["coefficient"])
        score = intercept + coefficient * float(raw_probability)
        return float(1.0 / (1.0 + math.exp(-score)))

    def _calculate_shap_values(self, pool: Pool):
        return self.model.get_feature_importance(pool, type="ShapValues")

    def explain_prediction(
        self, features: pd.DataFrame, top_n: int = 5
    ) -> Tuple[List[ExplanationFeature], Optional[str]]:
        try:
            pool = Pool(features, feature_names=self.feature_order, cat_features=[17])
            shap_values = self._calculate_shap_values(pool)
            contributions = shap_values[0][:-1]
            ranked = np.argsort(np.abs(contributions))[::-1][:top_n]
            output = []
            for index in ranked:
                contribution = float(contributions[index])
                direction = "increases_risk" if contribution > 0 else "decreases_risk"
                output.append(
                    ExplanationFeature(
                        feature=self.feature_order[int(index)],
                        contribution=round(contribution, 6),
                        direction=direction,
                    )
                )
            return output, None
        except Exception:
            return [], EXPLANATION_FAILURE_WARNING

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        request_data = request.model_dump() if hasattr(request, "model_dump") else request.dict()
        forbidden_seen = sorted(set(request_data.get("inputs", {}).keys()).intersection(FORBIDDEN_INPUTS))
        if forbidden_seen:
            raise ValueError(f"Forbidden target-defining inputs were sent to backend: {forbidden_seen}")

        if not self.lock_verification.get("verified"):
            raise RuntimeError("Prediction is unavailable because the model lock is not verified.")

        features = build_model_features(request.inputs, self.feature_order)
        pool = Pool(features, feature_names=self.feature_order, cat_features=[17])
        raw_probability = float(self.model.predict_proba(pool)[0, 1])
        screening_flag = raw_probability >= self.screening_threshold
        calibrated_probability = self.calibrate_probability(raw_probability)
        risk_band = assign_risk_band(calibrated_probability)
        message = build_non_diagnostic_message(screening_flag, risk_band)
        explanations, explanation_warning = self.explain_prediction(features)
        warnings = []

        if explanation_warning:
            warnings.append(explanation_warning)

        if request.model_version and request.model_version != self.model_version:
            warnings.append("Request model_version did not match locked backend model version. Locked model was used.")

        return PredictionResponse(
            request_id=request.request_id,
            model_version=self.model_version,
            raw_probability=round(raw_probability, 6),
            screening_threshold=self.screening_threshold,
            screening_flag=bool(screening_flag),
            calibrated_probability=round(calibrated_probability, 6),
            risk_band=risk_band,
            non_diagnostic_message=message,
            top_explanation_features=explanations,
            feature_count_used=len(self.feature_order),
            blocked_inputs_checked=True,
            warnings=warnings,
        )


_service: Optional[ModelService] = None


def get_model_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service


def reset_model_service() -> None:
    global _service
    _service = None
