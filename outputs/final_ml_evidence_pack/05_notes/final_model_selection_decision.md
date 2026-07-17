# Final Model Selection Decision

## Selected model

The selected model before final test evaluation is tuned CatBoost Run 22.

## Selected configuration

Feature set: combined_item_level_no_sums
Feature count: 38
Model family: CatBoost
Undersampling ratio: 5:1
Class weight mode: sqrt_ratio_weight
Iterations: 305
Learning rate: 0.03
Depth: 4
L2 leaf reg: 3
Random strength: 2.0
Border count: 128

## Selection justification

CatBoost was selected because it ranked highest by mean PR-AUC in the repeated cross-validation comparison of the original project model families. TabM was close, but CatBoost gave stronger PR-AUC and better interpretability for the next explainability stage.

The tuned CatBoost Run 22 configuration was selected because it ranked highest in the CatBoost-only repeated CV confirmation after tuning. It also produced better PR-AUC, precision, F1 and lower false-positive burden than the old 8-feature CatBoost baseline.

Supplementary imbalance-specific methods were tested after installing imbalanced-learn. BalancedRandomForest, EasyEnsemble, SMOTE Logistic Regression and SMOTE Random Forest did not outperform the selected tuned CatBoost model in repeated CV.

## Test-set rule

The test set was not used for model selection. It is used only once after the final model decision is frozen.
