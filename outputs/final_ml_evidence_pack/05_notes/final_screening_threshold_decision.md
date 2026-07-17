# Final Screening Threshold Decision

## Final selected model

CatBoost was selected as the final model family. The selected configuration is tuned CatBoost Run 22 using the `combined_item_level_no_sums` feature set.

## Threshold decision

Two operating thresholds are retained:

1. Primary screening threshold: 0.3
2. Balanced comparison threshold: 0.42

The primary threshold is 0.3 because the tool is intended for screening support. In screening, missing at-risk adolescents is more harmful than sending additional students for human review.

## Test performance at primary screening threshold

At threshold 0.3, the final model achieved:

- Precision: 0.1254
- Recall: 0.6032
- F1-score: 0.2077
- PR-AUC: 0.2163
- ROC-AUC: 0.7732
- True positives: 38
- False negatives: 25
- False positives: 265
- True negatives: 958

## Test performance at balanced comparison threshold

At threshold 0.42, the final model achieved:

- Precision: 0.1818
- Recall: 0.4762
- F1-score: 0.2632
- PR-AUC: 0.2163
- ROC-AUC: 0.7732
- True positives: 30
- False negatives: 33
- False positives: 135
- True negatives: 1088

## Interpretation

The balanced threshold is more selective and reduces false positives. However, the screening threshold identifies more true at-risk adolescents and misses fewer at-risk cases. Therefore, the primary system threshold is set to 0.3, while 0.42 is retained as a comparison threshold.
