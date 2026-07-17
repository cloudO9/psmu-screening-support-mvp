# Final Model Lock

This record defines the approved artefacts for the non-diagnostic PSMU screening-support backend.

## Locked model

- Model label: `final_tuned_catboost_run22`
- Model family: `CatBoostClassifier`
- Feature set: `combined_item_level_no_sums`
- Feature count: `38`
- Training strategy: `5:1 training-only undersampling`
- Class weighting: `sqrt_ratio_weight`

## Active backend artefacts

1. `outputs/models/final_selected_model/final_selected_catboost_model.cbm`
2. `outputs/models/final_selected_model/final_selected_feature_list.csv`
3. `outputs/models/final_selected_model/final_model_metadata.json`
4. `outputs/models/final_selected_model/final_threshold_config.json`
5. `outputs/models/final_selected_model/final_calibration_config.json`
6. `outputs/models/final_selected_model/final_sigmoid_calibrator.json`

The backend verifies all six hashes during startup. Prediction is unavailable if verification fails.

## Threshold and probability display

- Binary screening decision: raw CatBoost probability at or above `0.30`
- Balanced comparison threshold retained as evidence: `0.42`
- Calibration: sigmoid selected using validation-only repeated stratified cross-validation
- Calibrator fitting: full validation split after method selection
- Final test use: evaluation only after method selection
- Risk display probability: sigmoid-calibrated probability

Risk bands are descriptive communication categories and are not clinical thresholds. Their historical independence is limited because earlier exploratory evidence reviewed test-set band diagnostics.

## Forbidden inputs

`FB1, FB2, FB3, FB4, FB5, FB6, bsmas_total, target_at_risk, source_row_id`

## SHA-256 hashes

- Model: `4d0f938e0e41f082df8f0ad7a2178fe86d9093dcca7d6150191c25315893ffff`
- Feature list: `8baee0e375b380236532c28e7345cb639b504722e84267c2f231f6ee85cdacca`
- Metadata: `05ed3c37beb5e9fe2ebbf98dd8c4f4ccf5d378aeec9797c56989c52643450b44`
- Threshold config: `0fd32c5cf7131a45ef6feba034531294955c4920de457b62f6b8ab86f6477175`
- Calibration config: `4271538ca815340eb649627b58b2087f9def8cdaf395d2ee17883e628eecbbb7`
- Sigmoid calibrator: `612766fb20968d010034df99ba71c6c9ef9990708b5bbb28184105d03fae5fdb`

## Verification boundary

The lock JSON acts as the local trust record and checks the artefacts it names. It cannot securely validate its own integrity without an external signed or separately controlled trust source.
