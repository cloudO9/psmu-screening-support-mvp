from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FINAL_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_expanded_model"
THRESHOLD_DIR = PROJECT_ROOT / "outputs" / "tables" / "threshold_operating_point_analysis"

SOURCE_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "final_expanded_model"
FINAL_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "final_selected_model"
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FINAL_ARTIFACT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_selected_model_artifacts"
FINAL_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

NOTES_DIR = PROJECT_ROOT / "outputs" / "notes"
NOTES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
PROB_COL = "model_probability"

MODEL_LABEL = "final_tuned_catboost_run22"
PRIMARY_SCREENING_THRESHOLD = 0.30
BALANCED_THRESHOLD = 0.42


def evaluate_threshold(df, threshold, split_name, threshold_type):
    y_true = df[TARGET_COL].astype(int).to_numpy()
    y_prob = df[PROB_COL].astype(float).to_numpy()
    y_pred = (y_prob >= threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    beta = 2
    if precision == 0 and recall == 0:
        f2 = 0.0
    else:
        f2 = (1 + beta**2) * precision * recall / ((beta**2 * precision) + recall)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "model_label": MODEL_LABEL,
        "split": split_name,
        "threshold_type": threshold_type,
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_positive_count": int(y_pred.sum()),
        "actual_positive_count": int(y_true.sum()),
        "actual_negative_count": int((y_true == 0).sum()),
    }


def add_final_predictions(df):
    output = df.copy()

    output["screening_threshold"] = PRIMARY_SCREENING_THRESHOLD
    output["balanced_threshold"] = BALANCED_THRESHOLD

    output["screening_prediction"] = (
        output[PROB_COL].astype(float) >= PRIMARY_SCREENING_THRESHOLD
    ).astype(int)

    output["balanced_prediction"] = (
        output[PROB_COL].astype(float) >= BALANCED_THRESHOLD
    ).astype(int)

    output["screening_decision_label"] = np.where(
        output["screening_prediction"] == 1,
        "flag_for_human_review",
        "not_flagged_by_screening_threshold",
    )

    return output


def copy_model_and_feature_files():
    source_model = SOURCE_MODEL_DIR / f"{MODEL_LABEL}.cbm"
    dest_model = FINAL_MODEL_DIR / "final_selected_catboost_model.cbm"

    if source_model.exists():
        shutil.copy2(source_model, dest_model)

    source_feature_list = FINAL_TABLE_DIR / f"feature_list__{MODEL_LABEL}.csv"
    dest_feature_list = FINAL_MODEL_DIR / "final_selected_feature_list.csv"

    if source_feature_list.exists():
        shutil.copy2(source_feature_list, dest_feature_list)

    return source_model, dest_model, source_feature_list, dest_feature_list


def main():
    val_pred_path = FINAL_TABLE_DIR / f"validation_predictions__{MODEL_LABEL}.csv"
    test_pred_path = FINAL_TABLE_DIR / f"test_predictions__{MODEL_LABEL}.csv"

    if not val_pred_path.exists():
        raise FileNotFoundError(f"Validation predictions not found: {val_pred_path}")

    if not test_pred_path.exists():
        raise FileNotFoundError(f"Test predictions not found: {test_pred_path}")

    val_df = pd.read_csv(val_pred_path)
    test_df = pd.read_csv(test_pred_path)

    metric_rows = []

    for threshold_type, threshold in [
        ("primary_screening_threshold", PRIMARY_SCREENING_THRESHOLD),
        ("balanced_comparison_threshold", BALANCED_THRESHOLD),
    ]:
        metric_rows.append(
            evaluate_threshold(
                val_df,
                threshold,
                "validation",
                threshold_type,
            )
        )

        metric_rows.append(
            evaluate_threshold(
                test_df,
                threshold,
                "test",
                threshold_type,
            )
        )

    metrics_df = pd.DataFrame(metric_rows)

    metrics_path = FINAL_ARTIFACT_DIR / "01_final_selected_threshold_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    val_final_predictions = add_final_predictions(val_df)
    test_final_predictions = add_final_predictions(test_df)

    val_final_predictions.to_csv(
        FINAL_ARTIFACT_DIR / "02_validation_predictions_with_final_thresholds.csv",
        index=False,
    )

    test_final_predictions.to_csv(
        FINAL_ARTIFACT_DIR / "03_test_predictions_with_final_thresholds.csv",
        index=False,
    )

    source_model, dest_model, source_feature_list, dest_feature_list = copy_model_and_feature_files()

    threshold_config = {
        "model_label": MODEL_LABEL,
        "final_selected_model_file": str(dest_model),
        "final_selected_feature_list": str(dest_feature_list),
        "primary_screening_threshold": PRIMARY_SCREENING_THRESHOLD,
        "balanced_comparison_threshold": BALANCED_THRESHOLD,
        "primary_threshold_selection_rule": (
            "Selected from validation operating-point analysis as the best practical "
            "high-recall screening point with validation recall >= 0.70."
        ),
        "balanced_threshold_selection_rule": (
            "Selected from validation as max F1 with validation recall >= 0.60."
        ),
        "important_note": (
            "The model was selected before final test evaluation. The primary screening "
            "threshold is lower than the balanced threshold because the system is intended "
            "to flag possible at-risk adolescents for human review, not to diagnose."
        ),
    }

    threshold_config_path = FINAL_MODEL_DIR / "final_threshold_config.json"
    with open(threshold_config_path, "w", encoding="utf-8") as f:
        json.dump(threshold_config, f, indent=2)

    model_metadata = {
        "final_model": "CatBoostClassifier",
        "model_label": MODEL_LABEL,
        "feature_set": "combined_item_level_no_sums",
        "feature_count": 38,
        "training_strategy": "5:1 training-only undersampling",
        "class_weight_mode": "sqrt_ratio_weight",
        "iterations": 305,
        "learning_rate": 0.03,
        "depth": 4,
        "l2_leaf_reg": 3,
        "random_strength": 2.0,
        "border_count": 128,
        "primary_screening_threshold": PRIMARY_SCREENING_THRESHOLD,
        "balanced_comparison_threshold": BALANCED_THRESHOLD,
        "target": "target_at_risk, defined from BSMAS total >= 19",
        "leakage_control": "FB1 to FB6, bsmas_total and target_at_risk excluded from model inputs.",
        "test_set_policy": "Test set used only after model selection was frozen.",
    }

    metadata_path = FINAL_MODEL_DIR / "final_model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)

    decision_note_path = NOTES_DIR / "final_screening_threshold_decision.md"

    note = f"""# Final Screening Threshold Decision

## Final selected model

CatBoost was selected as the final model family. The selected configuration is tuned CatBoost Run 22 using the `combined_item_level_no_sums` feature set.

## Threshold decision

Two operating thresholds are retained:

1. Primary screening threshold: {PRIMARY_SCREENING_THRESHOLD}
2. Balanced comparison threshold: {BALANCED_THRESHOLD}

The primary threshold is {PRIMARY_SCREENING_THRESHOLD} because the tool is intended for screening support. In screening, missing at-risk adolescents is more harmful than sending additional students for human review.

## Test performance at primary screening threshold

At threshold {PRIMARY_SCREENING_THRESHOLD}, the final model achieved:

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

At threshold {BALANCED_THRESHOLD}, the final model achieved:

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

The balanced threshold is more selective and reduces false positives. However, the screening threshold identifies more true at-risk adolescents and misses fewer at-risk cases. Therefore, the primary system threshold is set to {PRIMARY_SCREENING_THRESHOLD}, while {BALANCED_THRESHOLD} is retained as a comparison threshold.
"""

    with open(decision_note_path, "w", encoding="utf-8") as f:
        f.write(note)

    summary_path = FINAL_ARTIFACT_DIR / "04_final_selected_model_artifact_summary.txt"

    lines = []
    lines.append("Final selected model threshold artefacts created.")
    lines.append(f"Final model folder: {FINAL_MODEL_DIR}")
    lines.append(f"Final artefact folder: {FINAL_ARTIFACT_DIR}")
    lines.append("")
    lines.append("Files created:")
    lines.append(f"1. {metrics_path}")
    lines.append(f"2. {FINAL_ARTIFACT_DIR / '02_validation_predictions_with_final_thresholds.csv'}")
    lines.append(f"3. {FINAL_ARTIFACT_DIR / '03_test_predictions_with_final_thresholds.csv'}")
    lines.append(f"4. {threshold_config_path}")
    lines.append(f"5. {metadata_path}")
    lines.append(f"6. {decision_note_path}")
    lines.append("")
    lines.append("Threshold metrics:")
    lines.append(metrics_df.to_string(index=False))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Final selected model threshold artefacts created.")
    print(f"Final model folder: {FINAL_MODEL_DIR}")
    print(f"Final artefact folder: {FINAL_ARTIFACT_DIR}")
    print("")
    print("Threshold metrics:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()