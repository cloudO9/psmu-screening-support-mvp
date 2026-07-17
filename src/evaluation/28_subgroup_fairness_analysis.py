from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VAL_PRED_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "final_selected_model_artifacts"
    / "04_validation_predictions_final_calibrated_sigmoid.csv"
)

TEST_PRED_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "final_selected_model_artifacts"
    / "05_test_predictions_final_calibrated_sigmoid.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_subgroup_fairness"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "final_subgroup_fairness"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
RAW_PROB_COL = "model_probability"
CALIBRATED_PROB_COL = "final_calibrated_probability"
SCREENING_PRED_COL = "screening_prediction"
SCREENING_THRESHOLD = 0.30


def safe_divide(numerator, denominator):
    if denominator == 0:
        return np.nan
    return float(numerator / denominator)


def prepare_prediction_file(path, split_name):
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    df = pd.read_csv(path)

    if TARGET_COL not in df.columns:
        raise ValueError(f"{TARGET_COL} not found in {path}")

    if RAW_PROB_COL not in df.columns:
        raise ValueError(f"{RAW_PROB_COL} not found in {path}")

    if SCREENING_PRED_COL not in df.columns:
        df[SCREENING_PRED_COL] = (
            df[RAW_PROB_COL].astype(float) >= SCREENING_THRESHOLD
        ).astype(int)

    df["split"] = split_name
    df["true_label"] = df[TARGET_COL].astype(int)
    df["prediction_label"] = df[SCREENING_PRED_COL].astype(int)

    if "Gender" in df.columns:
        df["gender_group"] = (
            df["Gender"]
            .astype("string")
            .fillna("missing")
            .replace({"": "missing"})
        )
    else:
        df["gender_group"] = "gender_not_available"

    if "Age" in df.columns:
        age_numeric = pd.to_numeric(df["Age"], errors="coerce")
        df["age_numeric"] = age_numeric

        df["age_group"] = np.select(
            [
                age_numeric.isna(),
                age_numeric <= 13,
                (age_numeric >= 14) & (age_numeric <= 15),
                age_numeric >= 16,
            ],
            [
                "age_missing",
                "age_13_or_below",
                "age_14_to_15",
                "age_16_or_above",
            ],
            default="age_other",
        )

        df["age_single_year"] = np.where(
            age_numeric.isna(),
            "age_missing",
            "age_" + age_numeric.round(0).astype("Int64").astype(str),
        )
    else:
        df["age_group"] = "age_not_available"
        df["age_single_year"] = "age_not_available"

    df["gender_age_group"] = (
        df["gender_group"].astype(str) + "__" + df["age_group"].astype(str)
    )

    return df


def compute_metrics_for_group(group_df):
    y_true = group_df["true_label"].astype(int).to_numpy()
    y_pred = group_df["prediction_label"].astype(int).to_numpy()
    y_prob = group_df[RAW_PROB_COL].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    count = len(group_df)
    positive_count = int(y_true.sum())
    negative_count = int((y_true == 0).sum())
    predicted_positive_count = int(y_pred.sum())
    predicted_negative_count = int((y_pred == 0).sum())

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    fpr = safe_divide(fp, fp + tn)
    fnr = safe_divide(fn, fn + tp)
    accuracy = safe_divide(tp + tn, count)
    predicted_positive_rate = safe_divide(predicted_positive_count, count)
    prevalence = safe_divide(positive_count, count)

    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        f1 = np.nan
        f2 = np.nan
    else:
        f1 = float(2 * precision * recall / (precision + recall))
        beta = 2
        f2 = float(
            (1 + beta**2) * precision * recall / ((beta**2 * precision) + recall)
        )

    if positive_count > 0 and negative_count > 0:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    if CALIBRATED_PROB_COL in group_df.columns:
        calibrated_mean = float(group_df[CALIBRATED_PROB_COL].mean())
        calibrated_median = float(group_df[CALIBRATED_PROB_COL].median())
    else:
        calibrated_mean = np.nan
        calibrated_median = np.nan

    if positive_count < 10 or negative_count < 10:
        stability_note = "interpret_cautiously_small_subgroup"
    else:
        stability_note = "sufficient_for_descriptive_reporting"

    return {
        "count": int(count),
        "positive_count": int(positive_count),
        "negative_count": int(negative_count),
        "prevalence": prevalence,
        "predicted_positive_count": int(predicted_positive_count),
        "predicted_negative_count": int(predicted_negative_count),
        "predicted_positive_rate": predicted_positive_rate,
        "accuracy": accuracy,
        "precision": precision,
        "recall_sensitivity": recall,
        "specificity": specificity,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "f1": f1,
        "f2": f2,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "mean_raw_probability": float(group_df[RAW_PROB_COL].mean()),
        "median_raw_probability": float(group_df[RAW_PROB_COL].median()),
        "mean_calibrated_probability": calibrated_mean,
        "median_calibrated_probability": calibrated_median,
        "stability_note": stability_note,
    }


def build_subgroup_metrics(df, subgroup_col, split_name):
    rows = []

    overall_metrics = compute_metrics_for_group(df)
    overall_metrics.update(
        {
            "split": split_name,
            "subgroup_variable": "overall",
            "subgroup_value": "overall",
        }
    )
    rows.append(overall_metrics)

    for subgroup_value, group_df in df.groupby(subgroup_col, dropna=False):
        metrics = compute_metrics_for_group(group_df)
        metrics.update(
            {
                "split": split_name,
                "subgroup_variable": subgroup_col,
                "subgroup_value": str(subgroup_value),
            }
        )
        rows.append(metrics)

    return pd.DataFrame(rows)


def build_gap_summary(metrics_df, split_name):
    rows = []

    metric_cols = [
        "recall_sensitivity",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
        "precision",
        "f1",
        "f2",
        "predicted_positive_rate",
        "prevalence",
    ]

    test_df = metrics_df[
        (metrics_df["split"] == split_name)
        & (metrics_df["subgroup_variable"] != "overall")
    ].copy()

    for subgroup_variable, group in test_df.groupby("subgroup_variable"):
        for metric in metric_cols:
            valid = group.dropna(subset=[metric]).copy()

            if len(valid) == 0:
                continue

            max_row = valid.loc[valid[metric].idxmax()]
            min_row = valid.loc[valid[metric].idxmin()]

            rows.append(
                {
                    "split": split_name,
                    "subgroup_variable": subgroup_variable,
                    "metric": metric,
                    "max_subgroup": max_row["subgroup_value"],
                    "max_value": float(max_row[metric]),
                    "min_subgroup": min_row["subgroup_value"],
                    "min_value": float(min_row[metric]),
                    "absolute_gap": float(max_row[metric] - min_row[metric]),
                    "number_of_subgroups_compared": int(len(valid)),
                }
            )

    return pd.DataFrame(rows)


def build_low_count_flags(metrics_df):
    subgroup_df = metrics_df[metrics_df["subgroup_variable"] != "overall"].copy()

    flagged = subgroup_df[
        (subgroup_df["positive_count"] < 10)
        | (subgroup_df["negative_count"] < 10)
        | (subgroup_df["count"] < 30)
    ].copy()

    if len(flagged) == 0:
        return pd.DataFrame(
            columns=[
                "split",
                "subgroup_variable",
                "subgroup_value",
                "count",
                "positive_count",
                "negative_count",
                "reason",
            ]
        )

    reasons = []

    for _, row in flagged.iterrows():
        reason_parts = []

        if row["count"] < 30:
            reason_parts.append("total_count_below_30")

        if row["positive_count"] < 10:
            reason_parts.append("positive_count_below_10")

        if row["negative_count"] < 10:
            reason_parts.append("negative_count_below_10")

        reasons.append("; ".join(reason_parts))

    flagged["reason"] = reasons

    return flagged[
        [
            "split",
            "subgroup_variable",
            "subgroup_value",
            "count",
            "positive_count",
            "negative_count",
            "reason",
        ]
    ].reset_index(drop=True)


def create_plots(metrics_df):
    try:
        import matplotlib.pyplot as plt

        test_df = metrics_df[
            (metrics_df["split"] == "test")
            & (metrics_df["subgroup_variable"].isin(["gender_group", "age_group"]))
        ].copy()

        for subgroup_variable in ["gender_group", "age_group"]:
            plot_df = test_df[test_df["subgroup_variable"] == subgroup_variable].copy()

            if len(plot_df) == 0:
                continue

            for metric in ["recall_sensitivity", "false_positive_rate", "precision", "f1"]:
                metric_df = plot_df.dropna(subset=[metric]).copy()

                if len(metric_df) == 0:
                    continue

                metric_df = metric_df.sort_values(metric, ascending=True)

                plt.figure(figsize=(9, 5))
                plt.barh(metric_df["subgroup_value"], metric_df[metric])
                plt.xlabel(metric)
                plt.ylabel(subgroup_variable)
                plt.title(f"Test {metric} by {subgroup_variable}")
                plt.tight_layout()

                safe_metric = metric.replace("/", "_")
                path = FIGURE_DIR / f"test_{safe_metric}_by_{subgroup_variable}.png"

                plt.savefig(path, dpi=200)
                plt.close()

    except Exception as exc:
        print(f"Could not create subgroup fairness plots: {exc}")


def main():
    val_df = prepare_prediction_file(VAL_PRED_PATH, "validation")
    test_df = prepare_prediction_file(TEST_PRED_PATH, "test")

    all_metrics = []

    subgroup_cols = [
        "gender_group",
        "age_group",
        "age_single_year",
        "gender_age_group",
    ]

    for split_name, df in [("validation", val_df), ("test", test_df)]:
        for subgroup_col in subgroup_cols:
            subgroup_metrics = build_subgroup_metrics(df, subgroup_col, split_name)
            all_metrics.append(subgroup_metrics)

    metrics_df = pd.concat(all_metrics, axis=0).reset_index(drop=True)

    gap_summary_df = pd.concat(
        [
            build_gap_summary(metrics_df, "validation"),
            build_gap_summary(metrics_df, "test"),
        ],
        axis=0,
    ).reset_index(drop=True)

    low_count_flags_df = build_low_count_flags(metrics_df)

    metrics_path = OUTPUT_DIR / "01_subgroup_metrics_validation_and_test.csv"
    gap_path = OUTPUT_DIR / "02_subgroup_metric_gap_summary.csv"
    low_count_path = OUTPUT_DIR / "03_low_count_subgroup_flags.csv"

    metrics_df.to_csv(metrics_path, index=False)
    gap_summary_df.to_csv(gap_path, index=False)
    low_count_flags_df.to_csv(low_count_path, index=False)

    test_gender_age_path = OUTPUT_DIR / "04_test_gender_age_intersection_metrics.csv"
    metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["subgroup_variable"] == "gender_age_group")
    ].to_csv(test_gender_age_path, index=False)

    test_main_path = OUTPUT_DIR / "05_test_gender_and_age_metrics_compact.csv"
    metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["subgroup_variable"].isin(["overall", "gender_group", "age_group"]))
    ].to_csv(test_main_path, index=False)

    create_plots(metrics_df)

    metadata = {
        "validation_predictions_path": str(VAL_PRED_PATH),
        "test_predictions_path": str(TEST_PRED_PATH),
        "target_col": TARGET_COL,
        "screening_threshold": SCREENING_THRESHOLD,
        "subgroup_variables": subgroup_cols,
        "important_note": (
            "Subgroup metrics are descriptive. Small subgroup positive counts can make "
            "recall, precision, PR-AUC and ROC-AUC unstable."
        ),
        "outputs": {
            "subgroup_metrics": str(metrics_path),
            "gap_summary": str(gap_path),
            "low_count_flags": str(low_count_path),
            "test_gender_age_intersection": str(test_gender_age_path),
            "test_gender_and_age_compact": str(test_main_path),
        },
    }

    metadata_path = OUTPUT_DIR / "06_subgroup_fairness_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary_path = OUTPUT_DIR / "07_subgroup_fairness_summary.txt"

    test_compact = metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["subgroup_variable"].isin(["overall", "gender_group", "age_group"]))
    ].copy()

    display_cols = [
        "split",
        "subgroup_variable",
        "subgroup_value",
        "count",
        "positive_count",
        "prevalence",
        "predicted_positive_count",
        "predicted_positive_rate",
        "precision",
        "recall_sensitivity",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
        "f1",
        "f2",
        "roc_auc",
        "pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "stability_note",
    ]

    lines = []
    lines.append("Subgroup fairness analysis complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append(f"Figure folder: {FIGURE_DIR}")
    lines.append("")
    lines.append("Test subgroup metrics, compact:")
    lines.append(test_compact[display_cols].to_string(index=False))
    lines.append("")
    lines.append("Metric gap summary, test:")
    lines.append(
        gap_summary_df[gap_summary_df["split"] == "test"]
        .sort_values(["subgroup_variable", "metric"])
        .to_string(index=False)
    )
    lines.append("")
    lines.append("Low-count subgroup flags:")
    if len(low_count_flags_df) > 0:
        lines.append(low_count_flags_df.to_string(index=False))
    else:
        lines.append("No low-count subgroup flags.")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Subgroup fairness analysis complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Figure folder: {FIGURE_DIR}")
    print("")
    print("Test subgroup metrics, compact:")
    print(test_compact[display_cols].to_string(index=False))
    print("")
    print("Metric gap summary, test:")
    print(
        gap_summary_df[gap_summary_df["split"] == "test"]
        .sort_values(["subgroup_variable", "metric"])
        .to_string(index=False)
    )
    print("")
    print("Low-count subgroup flags:")
    if len(low_count_flags_df) > 0:
        print(low_count_flags_df.to_string(index=False))
    else:
        print("No low-count subgroup flags.")


if __name__ == "__main__":
    main()