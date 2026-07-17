# Final ML Evidence Pack

Generated on: 2026-06-15 16:03:07

## Final selected model

- Model: tuned CatBoost Run 22
- Feature set: combined_item_level_no_sums
- Feature count: 38
- Training strategy: 5:1 training-only undersampling
- Class weight mode: sqrt ratio weight
- Primary screening threshold: raw probability >= 0.30
- Balanced comparison threshold: raw probability >= 0.42
- Final calibration method: sigmoid

## Final test performance

### primary_screening_threshold

- Threshold: 0.3
- Accuracy: 0.7745
- Precision: 0.1254
- Recall: 0.6032
- F1: 0.2077
- F2: 0.3423
- ROC-AUC: 0.7732
- PR-AUC: 0.2163
- TN: 958
- FP: 265
- FN: 25
- TP: 38

### balanced_comparison_threshold

- Threshold: 0.42
- Accuracy: 0.8694
- Precision: 0.1818
- Recall: 0.4762
- F1: 0.2632
- F2: 0.3597
- ROC-AUC: 0.7732
- PR-AUC: 0.2163
- TN: 1088
- FP: 135
- FN: 33
- TP: 30

## Calibration decision

Sigmoid calibration was selected for calibrated probability and risk-band display because it generalised better than isotonic calibration on the test set.

- Test sigmoid Brier score: 0.0429
- Test sigmoid log loss: 0.1698
- Test sigmoid ECE: 0.0066

## Explainability

Final explainability was completed using CatBoost feature importance and SHAP analysis on the test set.
The top features included depressive symptom items, self-esteem items, internet use, social media use, and engineered usage features.

## Error analysis

Final error analysis was completed at the screening threshold of 0.30. False negatives generally had weaker usage and psychosocial signals than true positives. False positives tended to show higher social media or internet use and lower self-esteem patterns than true negatives.

## Subgroup fairness

- Overall test recall: 0.6032
- Overall test precision: 0.1254
- Overall false positive rate: 0.2167
- Overall false negative rate: 0.3968

Subgroup results should be interpreted descriptively because some subgroup positive counts are small.

## Deployment readiness

The ML evidence, model artefacts, questionnaire mapping, and backend prediction contract are complete. The remaining work is frontend/backend implementation, UI integration, validation of questionnaire wording and feature formulas, and deployment testing.

## Important safety note

This model is not diagnostic. It should be used only as a screening-support tool with human review.
## July 2026 validation and calibration correction

The active calibration method is sigmoid. Method selection was corrected to use validation-only repeated stratified cross-validation, followed by fitting on the full validation split and final test evaluation after selection. The retained risk-band cutoffs are descriptive, non-clinical communication categories with a documented historical independence limitation. Active backend artefacts are verified by SHA-256 at startup.
