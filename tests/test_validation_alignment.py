import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.backend.feature_builder import build_model_features
from src.backend.main import app
from src.backend.model_lock_verification import ModelLockVerificationError, verify_locked_artifacts
from src.backend.model_service import (
    EXPLANATION_FAILURE_WARNING,
    get_model_service,
    reset_model_service,
)
from src.backend.schemas import PredictionRequest, QuestionnaireInputs
from src.backend.validation_contract import VALIDATION_CONTRACT, derive_questionnaire_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REQUEST = json.loads((PROJECT_ROOT / "src" / "backend" / "sample_request.json").read_text(encoding="utf-8"))
LOCK = json.loads((PROJECT_ROOT / "config" / "final_model_lock.json").read_text(encoding="utf-8"))
USER_FIELDS = [
    field_name
    for field_name, rule in VALIDATION_CONTRACT["fields"].items()
    if rule.get("user_entered")
]


def make_payload() -> dict:
    return copy.deepcopy(SAMPLE_REQUEST)


def set_valid_field_value(payload: dict, field_name: str, value):
    payload["inputs"][field_name] = value
    if field_name == "weekday_internet_sum":
        payload["inputs"]["weekday_internet_hours"] = 0 if value == 0 else 2.5
    elif field_name == "weekday_internet_hours":
        payload["inputs"]["weekday_internet_sum"] = 0 if float(value) == 0 else 4
    elif field_name == "weekend_internet_sum":
        payload["inputs"]["weekend_internet_hours"] = 0 if value == 0 else 4.5
    elif field_name == "weekend_internet_hours":
        payload["inputs"]["weekend_internet_sum"] = 0 if float(value) == 0 else 3
    elif field_name == "sns_days_last_week":
        payload["inputs"]["sns_hours_last_30_days"] = 1 if value == 1 else 4
    elif field_name == "sns_hours_last_30_days":
        payload["inputs"]["sns_days_last_week"] = 1 if value == 1 else 8


def invalid_edge_values(field_name: str):
    allowed = VALIDATION_CONTRACT["fields"][field_name]["allowed_values"]
    return min(allowed) - 1, max(allowed) + 1


@pytest.mark.parametrize("field_name", USER_FIELDS)
def test_minimum_allowed_value_is_valid(field_name):
    payload = make_payload()
    minimum = min(VALIDATION_CONTRACT["fields"][field_name]["allowed_values"])
    set_valid_field_value(payload, field_name, minimum)
    PredictionRequest.model_validate(payload)


@pytest.mark.parametrize("field_name", USER_FIELDS)
def test_maximum_allowed_value_is_valid(field_name):
    payload = make_payload()
    maximum = max(VALIDATION_CONTRACT["fields"][field_name]["allowed_values"])
    set_valid_field_value(payload, field_name, maximum)
    PredictionRequest.model_validate(payload)


@pytest.mark.parametrize("field_name", USER_FIELDS)
def test_value_below_minimum_is_rejected(field_name):
    payload = make_payload()
    below, _ = invalid_edge_values(field_name)
    payload["inputs"][field_name] = below
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


@pytest.mark.parametrize("field_name", USER_FIELDS)
def test_value_above_maximum_is_rejected(field_name):
    payload = make_payload()
    _, above = invalid_edge_values(field_name)
    payload["inputs"][field_name] = above
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


@pytest.mark.parametrize("field_name", USER_FIELDS)
def test_missing_required_field_is_rejected(field_name):
    payload = make_payload()
    del payload["inputs"][field_name]
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


@pytest.mark.parametrize("field_name", USER_FIELDS)
def test_string_data_type_is_rejected(field_name):
    payload = make_payload()
    payload["inputs"][field_name] = str(payload["inputs"][field_name])
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("field_name", "unsupported_value"),
    [
        ("weekday_internet_hours", 3.7),
        ("weekend_internet_hours", 5.5),
        ("gender", 3),
        ("sns_days_last_week", 4.5),
        ("sns_hours_last_30_days", 2.5),
        ("RSES1", 2.5),
        ("CESD1", 3.5),
    ],
)
def test_unsupported_categorical_values_are_rejected(field_name, unsupported_value):
    payload = make_payload()
    payload["inputs"][field_name] = unsupported_value
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


def test_unexpected_input_field_is_rejected():
    payload = make_payload()
    payload["inputs"]["unexpected_field"] = 1
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


def test_unexpected_top_level_field_is_rejected():
    payload = make_payload()
    payload["unexpected_field"] = 1
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


@pytest.mark.parametrize("derived_field", ["weekly_internet_time", "internet_use", "weekly_sns_time", "sns_use"])
def test_client_cannot_submit_derived_fields(derived_field):
    payload = make_payload()
    payload["inputs"][derived_field] = 1
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)


def test_zero_internet_days_and_zero_hours_is_valid():
    payload = make_payload()
    payload["inputs"].update(
        weekday_internet_sum=0,
        weekend_internet_sum=0,
        weekday_internet_hours=0,
        weekend_internet_hours=0,
    )
    request = PredictionRequest.model_validate(payload)
    assert derive_questionnaire_values(request.inputs.model_dump())["weekly_internet_time"] == 0


@pytest.mark.parametrize(
    "updates",
    [
        {"weekday_internet_sum": 0, "weekday_internet_hours": 1},
        {"weekend_internet_sum": 0, "weekend_internet_hours": 2.5},
    ],
)
def test_zero_days_and_positive_hours_is_rejected(updates):
    payload = make_payload()
    payload["inputs"].update(updates)
    with pytest.raises(ValidationError, match="internet-use days and typical hours"):
        PredictionRequest.model_validate(payload)


@pytest.mark.parametrize(
    "updates",
    [
        {"weekday_internet_sum": 2, "weekday_internet_hours": 0},
        {"weekend_internet_sum": 2, "weekend_internet_hours": 0},
    ],
)
def test_positive_days_and_zero_hours_is_rejected(updates):
    payload = make_payload()
    payload["inputs"].update(updates)
    with pytest.raises(ValidationError, match="internet-use days and typical hours"):
        PredictionRequest.model_validate(payload)


def test_positive_weekday_use_only_is_valid():
    payload = make_payload()
    payload["inputs"].update(
        weekday_internet_sum=3,
        weekday_internet_hours=1,
        weekend_internet_sum=0,
        weekend_internet_hours=0,
    )
    PredictionRequest.model_validate(payload)


def test_positive_weekend_use_only_is_valid():
    payload = make_payload()
    payload["inputs"].update(
        weekday_internet_sum=0,
        weekday_internet_hours=0,
        weekend_internet_sum=2,
        weekend_internet_hours=2.5,
    )
    PredictionRequest.model_validate(payload)


def test_valid_mixed_weekday_and_weekend_use_is_valid():
    PredictionRequest.model_validate(make_payload())


def test_social_media_none_days_with_positive_time_is_rejected():
    payload = make_payload()
    payload["inputs"]["sns_days_last_week"] = 1
    payload["inputs"]["sns_hours_last_30_days"] = 2
    with pytest.raises(ValidationError, match="must both be set to None"):
        PredictionRequest.model_validate(payload)


def test_social_media_positive_days_with_none_time_is_rejected():
    payload = make_payload()
    payload["inputs"]["sns_days_last_week"] = 2
    payload["inputs"]["sns_hours_last_30_days"] = 1
    with pytest.raises(ValidationError, match="must both be set to None"):
        PredictionRequest.model_validate(payload)


def test_social_media_time_is_not_required_to_be_below_general_internet_time():
    payload = make_payload()
    payload["inputs"].update(
        {
            "weekday_internet_sum": 0,
            "weekend_internet_sum": 0,
            "weekday_internet_hours": 0,
            "weekend_internet_hours": 0,
            "sns_days_last_week": 8,
            "sns_hours_last_30_days": 6,
        }
    )
    request = PredictionRequest.model_validate(payload)
    derived = derive_questionnaire_values(request.inputs.model_dump())
    assert derived["weekly_internet_time"] == 0
    assert derived["weekly_sns_time"] == 42


def test_derived_values_match_source_dataset_formulas():
    request = PredictionRequest.model_validate(make_payload())
    derived = derive_questionnaire_values(request.inputs.model_dump())
    assert derived == {
        "weekly_internet_time": 23.5,
        "internet_use": 1.0,
        "weekly_sns_time": 17.5,
        "sns_use": 1.0,
    }


def test_feature_builder_constructs_exactly_38_features_in_locked_order():
    service = get_model_service()
    request = PredictionRequest.model_validate(make_payload())
    features = build_model_features(request.inputs, service.feature_order)
    assert features.shape == (1, 38)
    assert list(features.columns) == service.feature_order
    assert features.loc[0, "Weekly_Internet_time2"] == 23.5
    assert features.loc[0, "Weekly_SNS_time2"] == 17.5
    assert features.loc[0, "Internet_use"] == 1.0
    assert features.loc[0, "SNS_use"] == 1.0


def test_locked_model_is_loaded_and_matches_contract():
    service = get_model_service()
    assert service.model_version == "final_tuned_catboost_run22"
    assert len(service.feature_order) == 38
    assert list(service.model.feature_names_) == service.feature_order
    assert service.lock_verification["verified"] is True
    assert service.lock_verification["verified_artifact_count"] == 6


def test_all_locked_hashes_are_valid():
    result = verify_locked_artifacts(copy.deepcopy(LOCK), PROJECT_ROOT)
    assert result["verified"] is True
    assert result["verified_artifact_count"] == 6


def copy_locked_artifacts(tmp_path: Path):
    temp_lock = copy.deepcopy(LOCK)
    for record in temp_lock["verification"].values():
        if isinstance(record, dict) and record.get("path") and record.get("sha256"):
            source = PROJECT_ROOT / record["path"]
            destination = tmp_path / record["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return temp_lock


def test_missing_locked_artifact_is_rejected(tmp_path):
    temp_lock = copy_locked_artifacts(tmp_path)
    (tmp_path / temp_lock["verification"]["model_file"]["path"]).unlink()
    with pytest.raises(ModelLockVerificationError, match="missing: CatBoost model"):
        verify_locked_artifacts(temp_lock, tmp_path)


def test_modified_model_artifact_is_rejected(tmp_path):
    temp_lock = copy_locked_artifacts(tmp_path)
    model_path = tmp_path / temp_lock["verification"]["model_file"]["path"]
    model_path.write_bytes(model_path.read_bytes() + b"modified")
    with pytest.raises(ModelLockVerificationError, match="CatBoost model"):
        verify_locked_artifacts(temp_lock, tmp_path)


def test_modified_feature_list_artifact_is_rejected(tmp_path):
    temp_lock = copy_locked_artifacts(tmp_path)
    feature_path = tmp_path / temp_lock["verification"]["feature_list_file"]["path"]
    feature_path.write_text(feature_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ModelLockVerificationError, match="feature list"):
        verify_locked_artifacts(temp_lock, tmp_path)


def test_successful_api_startup_with_approved_files():
    reset_model_service()
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "model_loaded": True,
            "feature_count": 38,
            "model_version": "final_tuned_catboost_run22",
        }


def test_model_lock_endpoint_reports_startup_verification():
    with TestClient(app) as client:
        response = client.get("/model-lock")
    assert response.status_code == 200
    body = response.json()
    assert body["lock_status"] == "locked_for_frontend_backend_integration"
    assert body["active_model"]["integrity_verified"] is True
    assert body["active_model"]["verified_artifact_count"] == 6


def test_successful_explanation_generation_returns_five_features():
    service = get_model_service()
    response = service.predict(PredictionRequest.model_validate(make_payload()))
    assert len(response.top_explanation_features) == 5
    assert EXPLANATION_FAILURE_WARNING not in response.warnings


def test_simulated_explanation_failure_returns_safe_warning(monkeypatch):
    service = get_model_service()

    def fail_shap(_pool):
        raise RuntimeError("internal path /sensitive/path should not be exposed")

    monkeypatch.setattr(service, "_calculate_shap_values", fail_shap)
    response = service.predict(PredictionRequest.model_validate(make_payload()))
    assert response.top_explanation_features == []
    assert EXPLANATION_FAILURE_WARNING in response.warnings
    assert "/sensitive/path" not in " ".join(response.warnings)
    assert 0 <= response.raw_probability <= 1


def test_valid_complete_prediction_request_succeeds():
    with TestClient(app) as client:
        response = client.post("/predict", json=make_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_version"] == "final_tuned_catboost_run22"
    assert body["feature_count_used"] == 38
    assert body["blocked_inputs_checked"] is True
    assert len(body["top_explanation_features"]) == 5
    assert 0 <= body["raw_probability"] <= 1
    assert 0 <= body["calibrated_probability"] <= 1


@pytest.mark.parametrize(
    "mutator",
    [
        lambda payload: payload["inputs"].update({"age": 14}),
        lambda payload: payload["inputs"].update({"age": 20}),
        lambda payload: payload["inputs"].update({"weekday_internet_sum": 5}),
        lambda payload: payload["inputs"].update({"weekend_internet_sum": 4}),
        lambda payload: payload["inputs"].update({"weekday_internet_hours": 3.7}),
        lambda payload: payload["inputs"].update({"weekend_internet_hours": 5.5}),
        lambda payload: payload["inputs"].update({"gender": 3}),
        lambda payload: payload["inputs"].update({"sns_days_last_week": 9}),
        lambda payload: payload["inputs"].update({"sns_hours_last_30_days": 7}),
        lambda payload: payload["inputs"].update({"RSES1": 5}),
        lambda payload: payload["inputs"].update({"CESD1": 0}),
        lambda payload: payload["inputs"].update({"sns_days_last_week": 1, "sns_hours_last_30_days": 2}),
        lambda payload: payload["inputs"].update({"weekday_internet_sum": 0, "weekday_internet_hours": 2.5}),
        lambda payload: payload["inputs"].update({"weekend_internet_sum": 2, "weekend_internet_hours": 0}),
        lambda payload: payload["inputs"].update({"weekly_internet_time": 23.5}),
        lambda payload: payload["inputs"].update({"FB1": 3}),
    ],
)
def test_corrected_rules_are_enforced_by_api(mutator):
    payload = make_payload()
    mutator(payload)
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422, response.text


def test_frontend_generated_contract_matches_backend_contract():
    subprocess.run(
        ["node", "frontend/scripts/sync-validation-contract.mjs"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    script = (
        "import contract from './frontend/src/data/validationContract.js';"
        "process.stdout.write(JSON.stringify(contract));"
    )
    completed = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    frontend_contract = json.loads(completed.stdout)
    assert frontend_contract == VALIDATION_CONTRACT


def test_all_38_features_have_plain_language_mappings():
    script = """
import fs from 'node:fs';
import { featureDescriptions } from './frontend/src/utils/interpretation.js';
const lines = fs.readFileSync('./outputs/models/final_selected_model/final_selected_feature_list.csv', 'utf8').trim().split(/\\r?\\n/);
const header = lines.shift().split(',');
const index = header.includes('feature_name') ? header.indexOf('feature_name') : header.indexOf('feature');
const features = lines.map((line) => line.split(',')[index]);
const missing = features.filter((feature) => !featureDescriptions[feature]);
const incomplete = features.filter((feature) => {
  const item = featureDescriptions[feature];
  return !item || !item.label || !item.meaning || !item.contributionMeaning;
});
process.stdout.write(JSON.stringify({ count: features.length, missing, incomplete }));
"""
    completed = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    assert result == {"count": 38, "missing": [], "incomplete": []}


def test_questionnaire_model_rejects_boolean_as_integer():
    payload = make_payload()
    payload["inputs"]["age"] = True
    with pytest.raises(ValidationError):
        QuestionnaireInputs.model_validate(payload["inputs"])
