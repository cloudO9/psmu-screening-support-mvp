# Final Calibration Decision

## Corrected method selection

Sigmoid calibration is retained for the final calibrated probability display. The method was reselected without using final-test performance.

The saved validation predictions were evaluated with repeated stratified 5-fold cross-validation repeated 20 times. Calibration models were fitted only on each validation-training fold and assessed on the held-out validation fold. Mean fold log loss was the primary selection metric because it penalises overconfident probability errors.

Validation-only selection results:

- Sigmoid mean log loss: 0.164815
- Sigmoid mean Brier score: 0.042585
- Sigmoid mean ECE: 0.021478
- Isotonic mean log loss: 0.174474
- Isotonic mean Brier score: 0.042182
- Isotonic mean ECE: 0.020855

Sigmoid had the lower mean validation-fold log loss. After selection, the sigmoid calibrator was fitted once on the full validation split. The final test set was then used only to evaluate the selected method.

Final selected-method test evaluation:

- Sigmoid Brier score: 0.042882
- Sigmoid log loss: 0.169774
- Sigmoid ECE: 0.006593

## Screening and risk display

The binary screening decision still uses the raw CatBoost probability threshold of 0.30. Calibration does not change the binary threshold.

The calibrated probability is used for these descriptive display bands:

- Low: p < 0.05
- Watchlist: 0.05 <= p < 0.10
- Elevated: 0.10 <= p < 0.20
- High: p >= 0.20

These bands are communication categories, not clinical thresholds. They existed before this correction, and earlier exploratory work reviewed test-set band diagnostics. The current correction therefore does not claim that the band boundaries are fully independent or clinically validated. They are retained for continuity and do not determine the raw screening flag.
