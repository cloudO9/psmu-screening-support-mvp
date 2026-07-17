from pathlib import Path
import json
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

FINAL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_expanded_model"

VAL_PRED_PATH = FINAL_OUTPUT_DIR / "validation_predictions__final_tuned_catboost_run22.csv"
TEST_PRED_PATH = FINAL_OUTPUT_DIR / "test_predictions__final_tuned_catboost_run22.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "threshold_operating_point_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
PROB_COL = "model_probability"


def evaluate_threshold(y_true, y_prob, threshold):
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
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_positive_count": int(y_pred.sum()),
    }


def build_threshold_table(df, split_name):
    y_true = df[TARGET_COL].astype(int).to_numpy()
    y_prob = df[PROB_COL].astype(float).to_numpy()

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    rows = []

    for threshold in thresholds:
        row = evaluate_threshold(y_true, y_prob, threshold)
        row["split"] = split_name
        row["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        row["pr_auc"] = float(average_precision_score(y_true, y_prob))
        rows.append(row)

    return pd.DataFrame(rows)


def select_operating_points(validation_threshold_df):
    selected_rows = []

    rules = [
        ("balanced_f1_recall_at_least_0_60", "f1", 0.60),
        ("high_recall_f1_recall_at_least_0_70", "f1", 0.70),
        ("high_recall_f1_recall_at_least_0_75", "f1", 0.75),
        ("very_high_recall_f1_recall_at_least_0_80", "f1", 0.80),
        ("best_f2_screening_weighted", "f2", None),
    ]

    for rule_name, metric, min_recall in rules:
        candidate_df = validation_threshold_df.copy()

        if min_recall is not None:
            candidate_df = candidate_df[candidate_df["recall"] >= min_recall].copy()

        if len(candidate_df) == 0:
            continue

        best = candidate_df.sort_values(
            by=[metric, "precision", "threshold"],
            ascending=[False, False, True],
        ).iloc[0].copy()

        best["selection_rule"] = rule_name
        selected_rows.append(best)

    fixed_thresholds = [0.42, 0.50, 0.30, 0.25, 0.20, 0.15, 0.10]

    for threshold in fixed_thresholds:
        match = validation_threshold_df[
            validation_threshold_df["threshold"].round(2) == round(threshold, 2)
        ]

        if len(match) == 0:
            continue

        row = match.iloc[0].copy()
        row["selection_rule"] = f"fixed_threshold_{threshold:.2f}"
        selected_rows.append(row)

    selected_df = pd.DataFrame(selected_rows)

    selected_df = selected_df.drop_duplicates(
        subset=["selection_rule"],
        keep="first",
    ).reset_index(drop=True)

    return selected_df


def apply_selected_thresholds(test_df, selected_validation_points):
    y_true = test_df[TARGET_COL].astype(int).to_numpy()
    y_prob = test_df[PROB_COL].astype(float).to_numpy()

    rows = []

    for _, selected_row in selected_validation_points.iterrows():
        threshold = float(selected_row["threshold"])
        test_metrics = evaluate_threshold(y_true, y_prob, threshold)

        row = {
            "selection_rule": selected_row["selection_rule"],
            "selected_threshold_from_validation": threshold,
            "validation_precision": float(selected_row["precision"]),
            "validation_recall": float(selected_row["recall"]),
            "validation_f1": float(selected_row["f1"]),
            "validation_f2": float(selected_row["f2"]),
            "validation_fp": int(selected_row["fp"]),
            "validation_fn": int(selected_row["fn"]),
            "validation_tp": int(selected_row["tp"]),
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_f2": test_metrics["f2"],
            "test_accuracy": test_metrics["accuracy"],
            "test_tn": test_metrics["tn"],
            "test_fp": test_metrics["fp"],
            "test_fn": test_metrics["fn"],
            "test_tp": test_metrics["tp"],
            "test_predicted_positive_count": test_metrics["predicted_positive_count"],
        }

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    if not VAL_PRED_PATH.exists():
        raise FileNotFoundError(f"Validation predictions not found: {VAL_PRED_PATH}")

    if not TEST_PRED_PATH.exists():
        raise FileNotFoundError(f"Test predictions not found: {TEST_PRED_PATH}")

    val_df = pd.read_csv(VAL_PRED_PATH)
    test_df = pd.read_csv(TEST_PRED_PATH)

    validation_threshold_df = build_threshold_table(val_df, "validation")
    test_threshold_df = build_threshold_table(test_df, "test")

    validation_threshold_df.to_csv(
        OUTPUT_DIR / "01_validation_threshold_sensitivity_005_to_095.csv",
        index=False,
    )

    test_threshold_df.to_csv(
        OUTPUT_DIR / "02_test_threshold_sensitivity_005_to_095_reporting_only.csv",
        index=False,
    )

    selected_validation_points = select_operating_points(validation_threshold_df)

    selected_validation_points.to_csv(
        OUTPUT_DIR / "03_selected_operating_points_from_validation.csv",
        index=False,
    )

    operating_point_test_results = apply_selected_thresholds(
        test_df,
        selected_validation_points,
    )

    operating_point_test_results = operating_point_test_results.sort_values(
        by=["test_recall", "test_f2", "test_f1"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    operating_point_test_results.to_csv(
        OUTPUT_DIR / "04_selected_operating_points_applied_to_test.csv",
        index=False,
    )

    metadata = {
        "validation_predictions_path": str(VAL_PRED_PATH),
        "test_predictions_path": str(TEST_PRED_PATH),
        "threshold_range": "0.05 to 0.95 by 0.01",
        "important_note": (
            "Operating points are selected using validation predictions. "
            "Test threshold table is for reporting and interpretation only, not for selecting the final threshold."
        ),
    }

    with open(OUTPUT_DIR / "05_threshold_operating_point_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary_path = OUTPUT_DIR / "06_threshold_operating_point_summary.txt"

    lines = []
    lines.append("Threshold operating-point analysis complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append("")
    lines.append("Selected validation operating points applied to test:")
    lines.append(operating_point_test_results.to_string(index=False))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Threshold operating-point analysis complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("")
    print("Selected validation operating points applied to test:")
    print(operating_point_test_results.to_string(index=False))


if __name__ == "__main__":
    main()