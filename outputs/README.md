# Outputs Directory Status

This directory contains both active deployment artefacts and historical academic evidence.

## Active deployment artefacts

Only these files are loaded by the backend:

```text
models/final_selected_model/final_selected_catboost_model.cbm
models/final_selected_model/final_selected_feature_list.csv
models/final_selected_model/final_model_metadata.json
models/final_selected_model/final_threshold_config.json
models/final_selected_model/final_calibration_config.json
models/final_selected_model/final_sigmoid_calibrator.json
```

The active model is `final_tuned_catboost_run22`, uses 38 features, applies the raw threshold 0.30 and uses sigmoid calibration for probability display.

## Final evidence

`final_ml_evidence_pack/` contains the current model, threshold, calibration, error-analysis, subgroup and explainability evidence selected for reporting.

## Historical and superseded evidence

Other folders remain for reproducibility and academic traceability. They may contain:

- Earlier eight-feature models
- Earlier feature sets
- Threshold 0.56 or other exploratory thresholds
- Isotonic calibration experiments
- Older CatBoost, logistic regression, random forest, XGBoost, TabM and ensemble models
- Test predictions from superseded experiments
- Earlier model names and balancing approaches

These files are not active backend sources and must not be described as the deployed implementation. The backend enforces this boundary through `config/final_model_lock.json` and startup hash verification.
