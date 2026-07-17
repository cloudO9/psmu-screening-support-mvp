# Final Questionnaire and Feature Mapping

## Purpose

This document maps the final selected CatBoost model features to the questionnaire and backend inputs required for the future frontend/backend implementation.

## Final model

- Model: tuned CatBoost Run 22
- Feature set: combined_item_level_no_sums
- Feature count: 38
- Primary screening threshold: raw probability >= 0.30
- Balanced comparison threshold: raw probability >= 0.42
- Risk-band probability: sigmoid calibrated probability

## Input design rule

The frontend should collect base questionnaire inputs. The backend should compute engineered features and pass the final 38 features to the saved CatBoost model in the exact saved feature order.

## Leakage rule

FB1 to FB6, bsmas_total and target_at_risk must not be used as model inputs because BSMAS defines the target.

## Mapping summary

- Total model features: 38
- Direct or precomputed input features: 27
- Engineered features requiring backend computation: 11
- Items requiring manual wording/formula review: 33

## Important implementation warning

For RSES and CES-D items, use the exact validated wording and coding from the original questionnaire or dataset codebook. Do not invent final scale wording in the frontend.

For engineered variables, the backend must reproduce the formulas used in the modelling dataset creation script before deployment.