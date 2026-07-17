# Frontend and Backend Validation Alignment Report

**Project:** Explainable, non-diagnostic screening-support application for adolescent Problematic Social Media Use

**Locked model:** `final_tuned_catboost_run22`

## 1. Outcome

The frontend and backend now use one authoritative JSON validation contract. The backend loads this contract directly and remains the security and data-integrity authority. A build script generates the frontend JavaScript contract from the same JSON file, and automated tests compare the generated frontend contract with the backend contract. Client-supplied derived values are no longer accepted. The backend derives all four derived inputs before constructing the locked model's 38 features.

The model, calibration configuration, sigmoid calibrator, threshold configuration, feature list, model metadata and final model lock file were not changed. Their SHA-256 hashes match the pre-edit backup exactly.

## 2. Project structure inspected

The ZIP was extracted and the following relevant areas were audited before editing:

- `frontend/src/data/questions.js`
- `frontend/src/components/QuestionField.jsx`
- `frontend/src/pages/QuestionnairePage.jsx`
- `frontend/src/api/predict.js`
- `src/backend/schemas.py`
- `src/backend/feature_builder.py`
- `src/backend/model_service.py`
- `src/backend/config.py`
- `src/backend/smoke_test_backend.py`
- `src/data_preparation/17_create_expanded_modeling_dataset.py`
- `src/deployment/29_final_questionnaire_feature_mapping.py`
- `src/deployment/30_backend_prediction_contract.py`
- `data/processed/expanded/modeling_dataset_expanded_all_rows.csv`
- `data/processed/expanded_shared_splits/train.csv`
- `data/processed/expanded_shared_splits/validation.csv`
- `data/processed/expanded_shared_splits/test.csv`
- final model metadata, feature list, calibration and threshold artefacts

## 3. Original validation problems

1. The frontend used exact questionnaire options for many fields, but the backend accepted broad float ranges.
2. The frontend day group labels and limits did not match the source formula. The model data groups Monday to Thursday as `C37_weekday_sum` and Friday to Sunday as `C37_weekend_sum`.
3. The frontend collected weekly totals and binary use indicators as separate user inputs, while the source dataset derives them mathematically.
4. The backend trusted client-supplied derived values, so internally inconsistent values could reach feature construction.
5. The frontend enforced `weekly_sns_time <= weekly_internet_time`. This is not supported by the dataset because the two totals come from separate questionnaire items. In the audited complete rows, 2,179 of 6,166 records had social-media time above general-internet time.
6. The frontend age range was 10 to 19 and the backend range was 10 to 30, while the locked model data contained ages 15 to 22.
7. No automated test verified that frontend and backend validation definitions were identical.

## 4. Complete user-input validation audit

| Field | Type | Frontend rule before | Backend rule before | Model or dataset requirement | Correct final rule | Change required |
|---|---|---|---|---|---|---|
| age | Integer age | Number input, 10 to 19 | Float, 10 to 30 | Observed model data: 15 to 22. Ages 20 to 22 are sparse. No ages 10 to 14. | Integer only: 15, 16, 17, 18, 19 | Yes |
| gender | Categorical code | Select: 1 or 2 | Float range 1 to 2, so non-integer values were possible | Dataset and model coding: 1 or 2 | Integer only: 1 or 2 | Yes |
| weekday_internet_sum | Integer count | 0 to 5, described as Monday to Friday | Float range 0 to 7 | C37_weekday_sum equals C37.2 + C37.3 + C37.4 + C37.5, Monday to Thursday, observed 0 to 4 | Integer only: 0, 1, 2, 3, 4 | Yes |
| weekend_internet_sum | Integer count | 0 to 2, described as Saturday and Sunday | Float range 0 to 7 | C37_weekend_sum equals C37.6 + C37.7 + C37.8, Friday to Sunday, observed 0 to 3 | Integer only: 0, 1, 2, 3 | Yes |
| weekday_internet_hours | Categorical numeric code | Select: 0, 0.5, 1, 2.5, 4.5, 6 | Any float from 0 to 24 | C38a_R uses exactly 0, 0.5, 1, 2.5, 4.5, 6 | Exactly 0, 0.5, 1, 2.5, 4.5, or 6 | Yes |
| weekend_internet_hours | Categorical numeric code | Select: 0, 0.5, 1, 2.5, 4.5, 6 | Any float from 0 to 24 | C38b_R uses exactly 0, 0.5, 1, 2.5, 4.5, 6 | Exactly 0, 0.5, 1, 2.5, 4.5, or 6 | Yes |
| sns_days_last_week | Categorical code | Select codes 1 to 8 | Any float from 0 to 8 | C39a exact codes 1 to 8, mapped to 0 to 7 days | Integer code: 1, 2, 3, 4, 5, 6, 7, or 8 | Yes |
| sns_hours_last_30_days | Categorical code | Select codes 1 to 6 | Any float from 0 to 24 | C40a exact codes 1 to 6, mapped to 0, 0.5, 1, 2.5, 4.5, or 6 hours | Integer code: 1, 2, 3, 4, 5, or 6 | Yes |
| RSES1 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES2 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES3 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES4 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES5 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES6 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES7 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES8 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES9 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| RSES10 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| CESD1 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| CESD2 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| CESD3 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| CESD4 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| CESD5 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |
| CESD6 | Likert code | Select: 1, 2, 3, or 4 | Any float from 0 to 5 | Questionnaire response code is 1 to 4. Small fractional processed-data anomalies are not valid user response categories. | Integer code: 1, 2, 3, or 4 | Yes |

### Field-type classification

- Continuous user-entered numeric fields: none. The hour selections are coded numeric categories, not arbitrary continuous values.
- Integer counts: age, Monday-to-Thursday internet-use count, Friday-to-Sunday internet-use count.
- Binary user-entered fields: none. Binary use indicators are derived by the backend.
- Categorical codes: gender, social-media day code, social-media time code and the two internet-hour categories.
- Likert-scale responses: RSES1 to RSES10 and CESD1 to CESD6, exact integers 1 to 4.
- Derived numeric values: weekly general-internet time and weekly social-media time.
- Derived binary values: internet-use indicator and social-media-use indicator.

## 5. Age-range verification

The expanded locked-model split files contain the following age distribution:

| Age | Train | Validation | Test |
|---:|---:|---:|---:|
| 15 | 379 | 103 | 101 |
| 16 | 1669 | 432 | 549 |
| 17 | 1497 | 351 | 460 |
| 18 | 437 | 104 | 136 |
| 19 | 89 | 27 | 31 |
| 20 | 30 | 7 | 4 |
| 21 | 8 | 2 | 2 |
| 22 | 1 | 1 | 0 |

The final MVP rule is ages **15 to 19 inclusive**. This is justified because all five ages are represented across train, validation and test data and remain within the current adolescent-focused interface scope. Ages 10 to 14 are rejected because no model data supports them. Ages 20 to 22 are rejected because they are outside the intended MVP interface scope and are represented by very small subgroups. Existing subgroup evidence explicitly marks several older single-year groups as requiring cautious interpretation.

Limitation: the locked model was trained using a small number of records aged 20 to 22, even though the current interface does not accept those ages. This restriction changes the deployment scope only. It does not retrain or alter the model. The application should not claim validation for ages outside 15 to 19.

## 6. Final authoritative validation contract

| Input | Final permitted values |
|---|---|
| Age | Integers 15, 16, 17, 18, 19 |
| Gender | Integer code 1 or 2 |
| Monday-to-Thursday internet-use days | Integers 0 to 4 |
| Friday-to-Sunday internet-use days | Integers 0 to 3 |
| Typical internet hours for each group | 0, 0.5, 1, 2.5, 4.5, 6 |
| Social-media days code | Integers 1 to 8, mapped to 0 to 7 days |
| Social-media time code | Integers 1 to 6, mapped to 0, 0.5, 1, 2.5, 4.5, 6 hours |
| RSES1 to RSES10 | Integer code 1, 2, 3, or 4 |
| CESD1 to CESD6 | Integer code 1, 2, 3, or 4 |

### Derived values

| Derived field | Backend formula | Valid result range |
|---|---|---|
| `weekly_internet_time` | `weekday_internet_sum * weekday_internet_hours + weekend_internet_sum * weekend_internet_hours` | 0 to 42 |
| `internet_use` | 1 when weekly internet time is above 0, otherwise 0 | 0 or 1 |
| `weekly_sns_time` | mapped social-media days multiplied by mapped social-media hours | 0 to 42 |
| `sns_use` | 1 when weekly social-media time is above 0, otherwise 0 | 0 or 1 |

### Cross-field rules

- Social-media day code 1, meaning None, must be paired with social-media time code 1, also meaning None. The reverse is also required.
- The API rejects all client-supplied derived fields as unexpected input.
- No rule requires weekly social-media time to be less than or equal to weekly general-internet time.
- Missing fields, wrong data types, unsupported category values and unexpected fields are rejected by the backend independently of frontend checks.

## 7. Implementation changes

### Authoritative contract and backend

- Added `config/questionnaire_validation_contract.json` as the canonical contract.
- Added `src/backend/validation_contract.py` to load the contract and calculate derived values.
- Replaced broad Pydantic ranges with strict Pydantic 2 validators in `src/backend/schemas.py`.
- Added the social-media None consistency rule as a Pydantic model validator.
- Removed derived fields from the request schema and made extra fields forbidden.
- Updated `src/backend/feature_builder.py` so the backend derives the four values before constructing the locked 38-feature frame.
- Updated the backend sample request, smoke test and backend README.

### Frontend

- Added `frontend/scripts/sync-validation-contract.mjs` to generate the frontend contract from the canonical JSON file.
- Added generated `frontend/src/data/validationContract.js`.
- Updated questionnaire controls to use the contract values.
- Corrected the day group wording and ranges to Monday to Thursday, 0 to 4, and Friday to Sunday, 0 to 3.
- Removed weekly totals and binary indicators from user-entered form fields.
- Added `frontend/src/utils/validation.js` to mirror exact-value and cross-field checks.
- Removed the unsupported social-media-total versus general-internet-total ordering rule.
- Updated API error formatting to expose clear field-level validation messages without exposing model internals.

### Tests

- Added `tests/test_validation_alignment.py` with 180 passing backend tests.
- Added `frontend/tests/validation.test.mjs` with 8 passing frontend contract and validation tests.
- Added package scripts that synchronise the contract before frontend test, lint, build and development commands.

## 8. Exact source files added or modified

- `config/questionnaire_validation_contract.json`
- `frontend/package.json`
- `frontend/scripts/sync-validation-contract.mjs`
- `frontend/src/api/predict.js`
- `frontend/src/components/QuestionField.jsx`
- `frontend/src/data/questions.js`
- `frontend/src/data/validationContract.js`
- `frontend/src/pages/QuestionnairePage.jsx`
- `frontend/src/utils/validation.js`
- `frontend/tests/validation.test.mjs`
- `requirements.txt`
- `src/backend/BACKEND_README.md`
- `src/backend/feature_builder.py`
- `src/backend/sample_request.json`
- `src/backend/schemas.py`
- `src/backend/smoke_test_backend.py`
- `src/backend/validation_contract.py`
- `tests/test_validation_alignment.py`
- `VALIDATION_ALIGNMENT_REPORT.md`

Generated verification evidence is stored under `validation_verification_logs/`. `validation_dataset_stats.json` records the audited dataset value distributions.

## 9. Commands executed and actual results

| Command or check | Actual result |
|---|---|
| `python -m compileall -q src tests` | Passed, no syntax or compilation errors |
| `python -m pytest -q tests/test_validation_alignment.py` | Passed, 180 tests passed in 1.91 seconds |
| `python -m src.backend.smoke_test_backend` | Passed, prediction returned 38 features, model loaded, blocked-input check true |
| `npm test` | Passed, 8 tests passed |
| `npm run lint` | Passed with no ESLint errors |
| `npm run build` | Passed with Vite 8.1.1, 25 modules transformed, build completed in 300 ms |
| Live valid `POST /predict` request | HTTP 200, model `final_tuned_catboost_run22`, 38 features used |
| Live invalid request set | All 18 invalid cases returned HTTP 422 |
| Locked artefact hash comparison | All 7 checked files matched the backup exactly |

Smoke-test prediction result: raw probability `0.084854`, calibrated probability `0.023234`, risk band `low`. These values are test evidence only and are not a clinical conclusion.

## 10. Locked artefact integrity

| File | SHA-256 | Backup match |
|---|---|---|
| `config/final_model_lock.json` | `351e85ddaa7448fee0bdb973634d6862bd6c99b1140ab25d5a8618e98fd7abbd` | Yes |
| `outputs/models/final_selected_model/final_calibration_config.json` | `013a57d9005904dd0bdde032566192b6964f0324c6a7eba7bfc11199e2208cf5` | Yes |
| `outputs/models/final_selected_model/final_model_metadata.json` | `05ed3c37beb5e9fe2ebbf98dd8c4f4ccf5d378aeec9797c56989c52643450b44` | Yes |
| `outputs/models/final_selected_model/final_selected_catboost_model.cbm` | `4d0f938e0e41f082df8f0ad7a2178fe86d9093dcca7d6150191c25315893ffff` | Yes |
| `outputs/models/final_selected_model/final_selected_feature_list.csv` | `8baee0e375b380236532c28e7345cb639b504722e84267c2f231f6ee85cdacca` | Yes |
| `outputs/models/final_selected_model/final_sigmoid_calibrator.json` | `5c79519086ecce864508a24b0bcd1bae7ee701b5bdc4930433c642d4e9d65045` | Yes |
| `outputs/models/final_selected_model/final_threshold_config.json` | `0fd32c5cf7131a45ef6feba034531294955c4920de457b62f6b8ab86f6477175` | Yes |

An equivalent mathematically consistent request was also evaluated through the pre-edit and post-edit feature pipelines. Both produced raw probability `0.084854` and calibrated probability `0.023234`, confirming that validation alignment did not alter prediction behaviour for equivalent valid feature values.

## 11. Corrected MVP functional-testing table

| Test ID | Function tested | Test evidence | Expected result | Actual result | Status |
|---|---|---|---|---|---|
| FT-01 | Accept minimum and maximum permitted values for every one of the 24 user-entered fields | Parameterized Pydantic tests | All boundary values validate | All tested boundary values validated | Passed |
| FT-02 | Reject values immediately below and above each field boundary | Parameterized Pydantic tests | Validation error | All tested values rejected | Passed |
| FT-03 | Reject unsupported coded and fractional values | Backend and live API tests | HTTP 422 or Pydantic validation error | All tested invalid codes rejected | Passed |
| FT-04 | Reject missing fields, string types, Boolean integer substitutions and unexpected fields | Backend tests and live API tests | Validation error | All tested malformed requests rejected | Passed |
| FT-05 | Reject client-supplied weekly totals and binary indicators | Backend tests and live API test | Extra-field validation error | All four derived fields rejected | Passed |
| FT-06 | Require social-media None responses to align | Frontend, backend and live API tests | Mismatched pair rejected | Both mismatch directions rejected | Passed |
| FT-07 | Derive weekly internet time and internet-use indicator | Backend and frontend formula tests | 23.5 hours and indicator 1 for sample | 23.5 and 1 produced | Passed |
| FT-08 | Derive weekly social-media time and social-media-use indicator | Backend and frontend formula tests | 17.5 hours and indicator 1 for sample | 17.5 and 1 produced | Passed |
| FT-09 | Construct model input in the locked order | Backend feature-builder test | Exactly 38 ordered features | Shape 1 by 38 and exact locked order | Passed |
| FT-10 | Run a complete prediction with the locked CatBoost model | Backend test, smoke test and live API request | HTTP 200 and valid response structure | HTTP 200, model loaded, 38 features used | Passed |
| FT-11 | Keep frontend and backend contracts synchronised | Python to Node contract comparison and frontend tests | Contracts identical | Contracts matched exactly | Passed |
| FT-12 | Build production frontend after validation changes | ESLint and Vite build | No lint or build failure | Lint and build passed | Passed |

## 12. Unresolved limitations

- The model was trained on processed data that includes a small number of ages 20 to 22, but the deployment contract intentionally limits the MVP to ages 15 to 19.
- The processed model dataset contains a small number of fractional RSES and CESD values, likely arising from preprocessing or imputation. These are not valid questionnaire choices, so the live application correctly accepts only the original integer response codes 1 to 4.
- Browser validation improves usability but cannot provide security. The backend remains authoritative.
- The application remains a non-diagnostic screening-support tool. Passing software tests does not establish clinical validation.
- No database, authentication system, model retraining or UI redesign was added.

## 13. Report-ready paragraph

Frontend and backend validation were aligned through a single machine-readable questionnaire contract. The contract defines the exact permitted categorical codes, integer counts and Likert responses accepted by the application, while the FastAPI backend independently enforces these rules using strict Pydantic 2 validation. Weekly internet time, weekly social-media time and their binary use indicators are now calculated by the backend from the original questionnaire codes instead of being trusted as client-supplied values. The frontend consumes a generated copy of the same contract to provide immediate user feedback, and automated consistency tests confirm that both layers remain synchronised. This approach preserves the locked 38-feature CatBoost prediction pipeline while preventing malformed or logically inconsistent requests from reaching the non-diagnostic screening-support model.
