# Full-System Audit and Correction Report

## Project

**Explainable, non-diagnostic screening-support application for adolescent Problematic Social Media Use**

Active model: `final_tuned_catboost_run22`

Audit source: the uploaded archive `CB011646FYPMIDPOINT_validation_aligned_fixed(2).zip`.

An untouched backup was preserved before editing. Its SHA-256 hash is:

```text
3919794d9089d429143fadabdf251f11c9522af1d209aa4578d271c294344832
```

## Executive result

The six requested areas were audited and corrected without retraining or replacing the locked CatBoost classifier. The frontend still uses the original hardcoded API address, the model label and 38-feature order are unchanged, the raw screening threshold remains 0.30, and the representative prediction output is unchanged. The final backend suite passed 199 tests, the frontend suite passed 19 tests, ESLint passed, the Vite production build passed, the existing backend smoke test passed, and live endpoint checks passed.

## Issue audit and root causes

| Issue | Confirmed root cause | Correction | Status |
|---|---|---|---|
| Internet-use consistency | Weekday and weekend day counts and duration codes were individually valid, but no rule required each day-count group to agree with its corresponding duration category. | Added matching frontend and Pydantic 2 group-level rules: zero days requires zero hours, and positive days requires positive hours, separately for Monday to Thursday and Friday to Sunday. | Corrected |
| Pre-filled answers | `defaultFormValues` contained valid answers for all 24 fields, allowing an untouched questionnaire to represent a complete request. | Replaced defaults with empty values, added disabled placeholders, completion checks, blocked incomplete submission and forced a fresh questionnaire state for a new assessment. | Corrected |
| Calibration selection | Sigmoid and isotonic methods had been compared using final-test performance, so the final test influenced method selection. | Reselected the method using validation-only repeated stratified 5-fold cross-validation repeated 20 times, then fitted sigmoid on the full validation split and used the test split only for final evaluation. | Corrected with limitation noted below |
| Feature explanations | Only 16 of the locked 38 features had explicit plain-language mappings. Missing features fell back to technical codes. | Added complete labels, meanings and non-causal contribution explanations for all 38 features. Added locked-list coverage tests. | Corrected |
| SHAP failure handling | Exceptions during SHAP generation were silently converted to an empty list. | Prediction now continues with a safe warning, no stack trace or internal path is exposed, and the result does not imply that no features contributed. | Corrected |
| Startup hash verification | The separate verifier checked only the model and feature list, and the backend did not enforce verification before loading. | Added startup verification for six active artefacts, blocked prediction until verification succeeds, and aligned `/health` and `/model-lock`. | Corrected |
| Documentation and historical evidence | The root README was incomplete, the frontend README was the Vite default, and active and historical outputs were not clearly separated. | Added project-specific documentation and an `outputs/README.md` that labels superseded experiments as academic development evidence. | Corrected |

## Final validation rules

### User-entered fields

| Field group | Final rule |
|---|---|
| Age | Integer code 15, 16, 17, 18 or 19 |
| Gender | Integer code 1 or 2 |
| Monday to Thursday internet-use days | Integer 0 to 4 |
| Friday to Sunday internet-use days | Integer 0 to 3 |
| Typical internet hours for each day group | Exactly 0, 0.5, 1, 2.5, 4.5 or 6 |
| Social-media days code | Integer code 1 to 8 |
| Social-media time code | Integer code 1 to 6 |
| RSES1 to RSES10 | Integer code 1 to 4 |
| CESD1 to CESD6 | Integer code 1 to 4 |

### Cross-field rules

1. `weekday_internet_sum == 0` if and only if `weekday_internet_hours == 0`.
2. `weekend_internet_sum == 0` if and only if `weekend_internet_hours == 0`.
3. Social-media day and time codes must both indicate no use, or both indicate some use.
4. No rule requires weekly social-media time to be below general weekly internet time because they are derived from separate questionnaire items.
5. Derived variables and unexpected fields are rejected from client input.

### Derived backend variables

The backend derives exactly four variables:

- `weekly_internet_time`
- `internet_use`
- `weekly_sns_time`
- `sns_use`

The frontend collects exactly 24 responses, and the locked model receives exactly 38 features in its approved order.

## Calibration methodology

### Original problem

The original implementation fitted calibrators using validation predictions, but selected sigmoid over isotonic after comparing their final-test results. This meant the test split influenced a modelling decision.

### Corrected procedure

1. Saved validation predictions were used for repeated stratified 5-fold cross-validation repeated 20 times.
2. Within each fold, a calibrator was fitted on the validation-training fold and evaluated on the held-out validation fold.
3. Mean fold log loss was the primary method-selection metric because it penalises overconfident probability errors.
4. Sigmoid was selected using validation data only.
5. The sigmoid calibrator was fitted on the full validation split.
6. The final test split was evaluated once after selection.

### Validation-only selection results

| Method | Mean Brier score | Mean log loss | Mean ECE | Selected |
|---|---:|---:|---:|---|
| Sigmoid | 0.042585 | 0.164815 | 0.021478 | Yes |
| Isotonic | 0.042182 | 0.174474 | 0.020855 | No |
| Uncalibrated | 0.084602 | 0.287712 | 0.160164 | No |

### Final selected-method test evaluation

| Metric | Sigmoid result |
|---|---:|
| Brier score | 0.042882 |
| Log loss | 0.169774 |
| ECE, 10 bins | 0.006593 |

The sigmoid intercept and coefficient did not change because fitting the selected method on the full validation split reproduced the existing numerical parameters:

- Intercept: `-4.062333318667304`
- Coefficient: `3.814860398191891`

The binary screening decision continues to use the raw CatBoost probability and threshold 0.30. Calibration is used only for the displayed calibrated probability and descriptive risk band.

### Remaining calibration limitation

The risk-band boundaries predated this correction, and earlier exploratory work reviewed final-test band diagnostics. The boundaries were therefore retained for continuity but are not claimed to be independently selected or clinically validated. They remain descriptive communication categories:

- Low: calibrated probability below 0.05
- Watchlist: 0.05 to below 0.10
- Elevated: 0.10 to below 0.20
- High: 0.20 or above

## Explanation coverage and failure handling

All 38 locked features now have:

- a user-friendly display label
- a short description of the represented questionnaire or engineered value
- a non-causal explanation of what a positive or negative model contribution means

The wording avoids diagnosis, causation and unsupported psychological claims. Technical names such as `RSES5`, `CESD1`, `C38b_R`, `C37_weekday_sum`, `Internet_use`, `Age` and `Gender` are no longer shown without understandable labels.

When SHAP succeeds, five local explanation features are returned. When SHAP fails, the prediction remains available and the response includes this safe warning:

> Feature-level explanations were unavailable for this result. The screening output was still produced, but the empty explanation list must not be interpreted as evidence that no features contributed.

## Startup hash verification

The backend verifies these six active artefacts before serving predictions:

1. CatBoost model file
2. Locked feature-list file
3. Final model metadata
4. Threshold configuration
5. Calibration configuration
6. Sigmoid calibrator

Verification checks the authoritative expected size and SHA-256 values stored in `config/final_model_lock.json`. Startup fails if a required artefact is missing or modified. `/health` only reports the model as loaded after verification, `/model-lock` reports `integrity_verified: true` and `verified_artifact_count: 6`, and `/predict` cannot use an unverified model.

A local JSON lock record cannot cryptographically verify its own integrity. Stronger supply-chain assurance would require an external signed hash or trusted deployment manifest. This remains an explicit limitation rather than being hidden.

## Important before-and-after comparison

| Item | Before | After | Result |
|---|---|---|---|
| Model identifier | `final_tuned_catboost_run22` | Same | Unchanged |
| CatBoost model SHA-256 | `4d0f938e...893ffff` | Same | Unchanged |
| Feature-list SHA-256 | `8baee0e3...5cdacca` | Same | Unchanged |
| Model metadata SHA-256 | `05ed3c37...650b44` | Same | Unchanged |
| Threshold-config SHA-256 | `0fd32c5c...6477175` | Same | Unchanged |
| Raw probability for smoke request | 0.084854 | 0.084854 | Unchanged |
| Calibrated probability | 0.023234 | 0.023234 | Unchanged |
| Screening threshold | 0.30 | 0.30 | Unchanged |
| Screening flag | false | false | Unchanged |
| Risk band | low | low | Unchanged |
| Feature count | 38 | 38 | Unchanged |
| Top explanation feature names and values | Five features | Same five features and values | Unchanged |
| Questionnaire initial state | Fully populated | Unanswered | Corrected |
| Calibration selection evidence | Test-influenced | Validation-only selection | Corrected |
| Startup artefacts verified | Not enforced | Six | Corrected |
| Plain-language mappings | 16 of 38 | 38 of 38 | Corrected |

The calibration and lock JSON hashes changed because their methodology, evidence and authoritative hash records were corrected. The calibrator's numerical sigmoid parameters remained unchanged.

## Updated technology-stack table

| Layer | Technology and verified environment | Purpose |
|---|---|---|
| Frontend | React 19.2.7, Vite 8.1.1, JavaScript, Node 22.16.0, npm 10.9.2 | Questionnaire, immediate validation and result display |
| Backend API | FastAPI 0.128.2, Uvicorn 0.48.0, Python 3.13.5 | Stateless HTTP API and startup lifecycle |
| Validation | Pydantic 2.13.4 plus shared JSON contract | Strict authoritative request validation and frontend synchronisation |
| Feature construction | pandas 2.2.3, NumPy 2.3.5 | Four derived variables and ordered 38-feature row |
| Classifier | CatBoost 1.2.8 | Locked raw screening probability and built-in SHAP values |
| Calibration | scikit-learn 1.8.0 methodology, stored sigmoid JSON parameters | Display probability and descriptive risk band |
| Backend testing | pytest 9.0.2, FastAPI TestClient, httpx | Validation, startup, API, hash and SHAP tests |
| Frontend testing | Node built-in test runner, ESLint 10.6.0, Vite build | Form-state, validation, mapping and build checks |
| Persistence | None | Stateless MVP, no database |
| Authentication | None | No persistent user records in current scope |

## Executed commands and actual results

| Command | Actual result |
|---|---|
| `python -m compileall -q src tests` | Passed |
| `python -m pytest -q` | 199 passed in 2.33 seconds |
| `python -m src.deployment.32_verify_final_model_lock` | Passed, 6 hashes verified, 38-feature order verified |
| `python -m src.evaluation.25b_finalize_sigmoid_calibration_artifacts` | Passed, validation-only method-selection consistency confirmed |
| `python -m src.backend.smoke_test_backend` | Passed, raw 0.084854, calibrated 0.023234, 38 features and five explanations |
| `npm test` | 19 passed, 0 failed |
| `npm run lint` | Passed |
| `npm run build` | Passed, production bundle generated |
| Live `GET /health` | HTTP 200, verified model loaded, 38 features |
| Live `GET /model-lock` | HTTP 200, integrity verified, six artefacts |
| Live valid `POST /predict` | HTTP 200, 38 features, five explanations, no warnings |
| Live inconsistent internet requests | All four corrected invalid combinations returned HTTP 422 |
| Live valid internet combinations | Zero-use, weekday-only, weekend-only and mixed requests returned HTTP 200 |
| Original-versus-final representative prediction comparison | All important outputs and SHAP values identical |
| System alignment assertion script | 24 inputs, 4 derived variables, 38 features, no BSMAS/FB target features, no database/auth dependencies |

## Updated MVP functional-testing table

| ID | Function tested | Actual result |
|---|---|---|
| FT-01 | Exact allowed values, boundaries, missing fields, wrong types and extra fields | Passed |
| FT-02 | Zero internet days with zero duration | Passed |
| FT-03 | Zero weekday or weekend days with positive duration | Rejected correctly |
| FT-04 | Positive weekday or weekend days with zero duration | Rejected correctly |
| FT-05 | Weekday-only, weekend-only and mixed internet use | Passed |
| FT-06 | Social-media no-use coding consistency | Passed |
| FT-07 | Untouched form submission | Blocked |
| FT-08 | Partially completed form submission | Blocked |
| FT-09 | Fully completed valid form | Passed |
| FT-10 | New-assessment reset | Returned all 24 responses to unanswered state |
| FT-11 | Frontend/backend validation-contract equality | Passed |
| FT-12 | Four derived variables and exact 38-feature construction | Passed |
| FT-13 | No BSMAS target-defining fields in deployed features | Passed |
| FT-14 | Locked model and exact feature order | Passed |
| FT-15 | Valid model hashes | Passed, six artefacts |
| FT-16 | Missing locked artefact | Startup verification rejected it |
| FT-17 | Modified model artefact | Startup verification rejected it |
| FT-18 | Modified feature-list artefact | Startup verification rejected it |
| FT-19 | Approved startup, `/health` and `/model-lock` | Passed |
| FT-20 | Complete 38-feature interpretation mapping | Passed |
| FT-21 | Successful SHAP explanation generation | Five local features returned |
| FT-22 | Simulated SHAP failure | Prediction returned with safe warning and no internal path |
| FT-23 | Existing smoke test | Passed |
| FT-24 | Frontend ESLint | Passed |
| FT-25 | Vite production build | Passed |
| FT-26 | Hardcoded API base address unchanged | Passed |
| FT-27 | No database or authentication introduced | Passed |

## Scope and unresolved limitations

- The application is non-diagnostic and is intended for adult or professional review.
- The enforced MVP age scope is 15 to 19. It must not claim performance for younger adolescents absent from the modelling data or for ages outside the interface scope.
- The locked CatBoost classifier was not retrained, so stricter live-input consistency rules do not retroactively alter historical source rows.
- Risk bands remain descriptive and retain the historical test-review limitation stated above.
- The local lock manifest is not externally signed and therefore depends on repository trust.
- No database or authentication is required because the current MVP is stateless and stores no personal records.
- The hardcoded frontend API address remains `http://127.0.0.1:8000` exactly as requested.
- The system is not clinically validated and must not be represented as a diagnostic tool.

## Exact files added or modified

- `FULL_SYSTEM_AUDIT_REPORT.md`
- `outputs/README.md`
- `outputs/final_ml_evidence_pack/01_model_artifacts/final_sigmoid_calibrator.json`
- `outputs/final_ml_evidence_pack/02_key_tables/00_validation_cv_calibration_selection.csv`
- `outputs/tables/final_calibration/00_validation_cv_method_selection.csv`
- `outputs/tables/final_calibration/00b_validation_cv_fold_metrics.csv`
- `outputs/tables/final_calibration/05_final_sigmoid_risk_band_summary.csv`
- `src/backend/model_lock_verification.py`
- `FINAL_MODEL_LOCK.md`
- `README.md`
- `config/final_model_lock.json`
- `config/questionnaire_validation_contract.json`
- `frontend/README.md`
- `frontend/src/App.jsx`
- `frontend/src/components/QuestionField.jsx`
- `frontend/src/data/questions.js`
- `frontend/src/data/validationContract.js`
- `frontend/src/pages/QuestionnairePage.jsx`
- `frontend/src/pages/ResultPage.jsx`
- `frontend/src/utils/interpretation.js`
- `frontend/src/utils/validation.js`
- `frontend/tests/validation.test.mjs`
- `outputs/figures/final_calibration/02_reliability_sigmoid_test.png`
- `outputs/final_ml_evidence_pack/01_model_artifacts/final_calibration_config.json`
- `outputs/final_ml_evidence_pack/02_key_tables/01_calibration_metrics.csv`
- `outputs/final_ml_evidence_pack/02_key_tables/06_final_sigmoid_risk_band_summary.csv`
- `outputs/final_ml_evidence_pack/04_specs/final_model_lock.json`
- `outputs/final_ml_evidence_pack/04_specs/final_model_lock.md`
- `outputs/final_ml_evidence_pack/05_notes/final_calibration_decision.md`
- `outputs/final_ml_evidence_pack/README_final_ml_evidence_pack.md`
- `outputs/models/final_selected_model/final_calibration_config.json`
- `outputs/models/final_selected_model/final_sigmoid_calibrator.json`
- `outputs/notes/final_calibration_decision.md`
- `outputs/tables/final_calibration/01_calibration_metrics.csv`
- `outputs/tables/final_calibration/02_reliability_bins.csv`
- `outputs/tables/final_calibration/03_validation_predictions_calibrated.csv`
- `outputs/tables/final_calibration/04_test_predictions_calibrated.csv`
- `outputs/tables/final_calibration/06_calibration_summary.txt`
- `outputs/tables/final_selected_model_artifacts/04_validation_predictions_final_calibrated_sigmoid.csv`
- `outputs/tables/final_selected_model_artifacts/05_test_predictions_final_calibrated_sigmoid.csv`
- `outputs/tables/final_selected_model_artifacts/06_final_sigmoid_risk_band_summary.csv`
- `outputs/tables/final_selected_model_artifacts/07_final_calibration_method_comparison.csv`
- `outputs/tables/final_selected_model_artifacts/08_final_sigmoid_calibration_summary.txt`
- `src/backend/BACKEND_README.md`
- `src/backend/config.py`
- `src/backend/main.py`
- `src/backend/model_service.py`
- `src/backend/schemas.py`
- `src/deployment/32_verify_final_model_lock.py`
- `src/evaluation/25_calibrate_final_expanded_model.py`
- `src/evaluation/25b_finalize_sigmoid_calibration_artifacts.py`
- `tests/test_validation_alignment.py`

No files were deleted.

## Report-ready implementation paragraph

The completed MVP uses a React and Vite questionnaire frontend with a stateless FastAPI and Pydantic 2 backend. A shared machine-readable validation contract now controls all 24 required user responses and enforces matching internet-use day and duration combinations in both layers, while the backend remains authoritative for direct API requests. Four usage variables are derived server-side and combined with questionnaire items to construct the locked 38-feature input for `final_tuned_catboost_run22`. The unchanged raw CatBoost probability is compared with the approved 0.30 screening threshold, while a sigmoid calibrator, selected using validation-only repeated cross-validation and fitted on the full validation split, supplies the displayed probability and descriptive risk band. Backend startup verifies six approved artefacts before prediction, and all 38 features have non-causal plain-language explanation mappings. CatBoost built-in SHAP values provide five local contributions when available, while a safe warning is returned if explanation generation fails. The application remains non-diagnostic, stateless and intended for appropriate human review.
