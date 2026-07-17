# PSMU Screening-Support Backend

The FastAPI backend loads the six active locked artefacts listed in `config/final_model_lock.json`. It does not train or replace the CatBoost classifier.

## Startup integrity verification

Before predictions are served, startup verifies the configured size and SHA-256 hash for:

1. CatBoost model
2. Final feature list
3. Model metadata
4. Threshold configuration
5. Calibration configuration
6. Sigmoid calibrator

A missing or changed required artefact prevents successful startup and prediction. Error messages identify the artefact category without exposing local system paths.

Manual verification:

```bash
python -m src.deployment.32_verify_final_model_lock
```

## Request contract

The backend accepts exactly 24 user-entered questionnaire fields and rejects extra fields. It derives:

```text
weekly_internet_time
internet_use
weekly_sns_time
sns_use
```

It enforces exact coded values, supported ages 15 to 19, internet-use day and duration consistency, and social-media no-use consistency.

## Prediction pipeline

- Build the locked 38 features in the approved order.
- Apply the unchanged CatBoost classifier.
- Compare raw probability with threshold 0.30.
- Apply the sigmoid calibrator only for displayed calibrated probability.
- Assign descriptive risk bands from the calibrated probability.
- Return five CatBoost SHAP explanation features when available.
- If SHAP fails, preserve the screening result and return a safe warning with an empty explanation list.

## Run

From the project root:

```bash
uvicorn src.backend.main:app --host 127.0.0.1 --port 8000
```

## Endpoints

```text
GET  /
GET  /health
GET  /model-lock
POST /predict
```

## Tests

```bash
python -m compileall -q src tests
python -m pytest -q
python -m src.backend.smoke_test_backend
```
