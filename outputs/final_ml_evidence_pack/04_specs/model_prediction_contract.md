# Model Prediction Contract

## Purpose

This document defines how the final machine-learning model should be used by the future backend. It is a specification only. It does not implement the backend.

## Final selected model

- Model label: `final_tuned_catboost_run22`
- Model family: CatBoostClassifier
- Feature set: `combined_item_level_no_sums`
- Feature count: 38
- Training strategy: 5:1 training-only undersampling
- Class weight mode: sqrt ratio weight
- Primary screening threshold: raw probability >= 0.30
- Balanced comparison threshold: raw probability >= 0.42
- Calibrated probability method: sigmoid

## Final model files

- Model file: `C:\FYP\psmu_v2\outputs\models\final_selected_model\final_selected_catboost_model.cbm`
- Feature list: `C:\FYP\psmu_v2\outputs\models\final_selected_model\final_selected_feature_list.csv`
- Threshold config: `C:\FYP\psmu_v2\outputs\models\final_selected_model\final_threshold_config.json`
- Calibration config: `C:\FYP\psmu_v2\outputs\models\final_selected_model\final_calibration_config.json`

## Critical backend rule

The backend must compute all engineered features and pass the final 38 features to CatBoost in the exact saved feature order. Changing feature order or coding will invalidate predictions.

## Forbidden inputs

The backend must not use `FB1` to `FB6`, `bsmas_total`, `target_at_risk`, or `source_row_id` as model inputs. The BSMAS items define the target and would create leakage.

## Required base inputs

| base_input_name | input_group | allowed_input_type | frontend_control | manual_review_required |
| --- | --- | --- | --- | --- |
| age | demographic | number | number_input | False |
| gender | demographic | categorical | select | False |
| CESD1 | depressive_symptoms | ordinal | radio_or_select | True |
| CESD2 | depressive_symptoms | ordinal | radio_or_select | True |
| CESD3 | depressive_symptoms | ordinal | radio_or_select | True |
| CESD4 | depressive_symptoms | ordinal | radio_or_select | True |
| CESD5 | depressive_symptoms | ordinal | radio_or_select | True |
| CESD6 | depressive_symptoms | ordinal | radio_or_select | True |
| weekday_internet_hours | internet_use | number | number_input | False |
| weekday_internet_sum | internet_use | number | computed_or_number_input | True |
| weekend_internet_hours | internet_use | number | number_input | False |
| weekend_internet_sum | internet_use | number | computed_or_number_input | True |
| weekly_internet_time | internet_use | number | computed_backend_feature | True |
| RSES1 | self_esteem | ordinal | radio_or_select | True |
| RSES10 | self_esteem | ordinal | radio_or_select | True |
| RSES2 | self_esteem | ordinal | radio_or_select | True |
| RSES3 | self_esteem | ordinal | radio_or_select | True |
| RSES4 | self_esteem | ordinal | radio_or_select | True |
| RSES5 | self_esteem | ordinal | radio_or_select | True |
| RSES6 | self_esteem | ordinal | radio_or_select | True |
| RSES7 | self_esteem | ordinal | radio_or_select | True |
| RSES8 | self_esteem | ordinal | radio_or_select | True |
| RSES9 | self_esteem | ordinal | radio_or_select | True |
| sns_days_last_week | sns_use | integer | number_input | False |
| sns_hours_last_30_days | sns_use | number | number_input | True |
| sns_use | sns_use | number_or_category | number_or_select | True |
| weekly_sns_time | sns_use | number | computed_backend_feature | True |

## Engineered backend features

| feature_name | feature_category | dependencies_or_base_inputs | manual_review_required |
| --- | --- | --- | --- |
| Internet_use | internet_use_engineered | Internet_use | True |
| internet_total_days | internet_use_engineered | internet_total_days | True |
| weekend_heavy_ratio | ratio_engineered | C37_weekend_sum; C37_weekday_sum | True |
| weekend_minus_weekday_hours | other_model_feature | weekend_minus_weekday_hours | True |
| weekly_sns_to_internet_ratio | social_media_use_engineered | Weekly_SNS_time2; Weekly_Internet_time2 | True |
| sns_hours_per_sns_day | social_media_use_engineered | Weekly_SNS_time2; C39a | True |
| sns_30day_avg_daily_hours | social_media_use_engineered | C40a | True |
| rses_positive_statement_mean_raw | self_esteem_engineered | RSES item subset used in feature engineering script | True |
| rses_negative_statement_mean_raw | self_esteem_engineered | RSES item subset used in feature engineering script | True |
| cesd_affective_mean | depressive_symptom_engineered | CESD item subset used in feature engineering script | True |
| cesd_effort_concentration_mean | depressive_symptom_engineered | CESD item subset used in feature engineering script | True |

## Prediction output

The backend should return:

- Raw model probability
- Screening threshold
- Screening flag
- Screening decision label
- Sigmoid calibrated probability
- Risk band
- Non-diagnostic disclaimer

## Risk bands

- Low: p < 0.05
- Watchlist: 0.05 <= p < 0.10
- Elevated: 0.10 <= p < 0.20
- High: p >= 0.20

## Final screening threshold performance

| split | threshold_type | threshold | accuracy | precision | recall | f1 | f2 | roc_auc | pr_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | primary_screening_threshold | 0.3 | 0.7809152872444012 | 0.1491935483870967 | 0.7254901960784313 | 0.2474916387959866 | 0.40929203539823 | 0.830902442944391 | 0.2752550883310134 | 765 | 211 | 14 | 37 |
| test | primary_screening_threshold | 0.3 | 0.7744945567651633 | 0.1254125412541254 | 0.6031746031746031 | 0.2076502732240437 | 0.3423423423423423 | 0.7731573414320756 | 0.2162946941229338 | 958 | 265 | 25 | 38 |
| validation | balanced_comparison_threshold | 0.42 | 0.8607594936708861 | 0.2051282051282051 | 0.6274509803921569 | 0.3091787439613526 | 0.4444444444444444 | 0.830902442944391 | 0.2752550883310134 | 852 | 124 | 19 | 32 |
| test | balanced_comparison_threshold | 0.42 | 0.8693623639191291 | 0.1818181818181818 | 0.4761904761904761 | 0.2631578947368421 | 0.3597122302158274 | 0.7731573414320756 | 0.2162946941229338 | 1088 | 135 | 33 | 30 |

## Safety statement

This model is not diagnostic. It should be used only as a screening-support tool. A positive flag means the adolescent may need human review. It does not confirm problematic social media use.

## Remaining implementation work

- Implement backend input validation.
- Implement engineered feature calculation exactly as in the modelling pipeline.
- Load CatBoost model and apply feature order.
- Apply raw threshold 0.30 for screening flag.
- Apply sigmoid calibration for risk-band probability display.
- Build frontend questionnaire using the reviewed wording and coding.
- Add clear non-diagnostic wording in the UI.

## Manual review required before app implementation

The questionnaire wording and coding for RSES, CES-D, C40a, SNS_use and engineered feature formulas must be checked against the original dataset codebook and feature-engineering scripts before frontend/backend implementation.