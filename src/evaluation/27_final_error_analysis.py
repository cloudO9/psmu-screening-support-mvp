from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "test.csv"

FINAL_PRED_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "final_selected_model_artifacts"
    / "05_test_predictions_final_calibrated_sigmoid.csv"
)

OLD_BASELINE_PRED_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "final_expanded_model"
    / "test_predictions__old8_under3_ratio_weight.csv"
)

FEATURE_LIST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_selected_model"
    / "final_selected_feature_list.csv"
)

SHAP_IMPORTANCE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "final_explainability"
    / "03_global_shap_importance_test.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_error_analysis"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "final_error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
RAW_PROB_COL = "model_probability"
CALIBRATED_PROB_COL = "final_calibrated_probability"
RISK_BAND_COL = "final_risk_band"
SCREENING_PRED_COL = "screening_prediction"
SCREENING_THRESHOLD = 0.30


def load_feature_list():
    if not FEATURE_LIST_PATH.exists():
        raise FileNotFoundError(f"Feature list not found: {FEATURE_LIST_PATH}")

    df = pd.read_csv(FEATURE_LIST_PATH)

    if "feature_name" not in df.columns:
        raise ValueError(f"feature_name column missing in {FEATURE_LIST_PATH}")

    return df["feature_name"].dropna().astype(str).tolist()


def prepare_predictions():
    if not FINAL_PRED_PATH.exists():
        raise FileNotFoundError(f"Final prediction file not found: {FINAL_PRED_PATH}")

    df = pd.read_csv(FINAL_PRED_PATH)

    if TARGET_COL not in df.columns:
        raise ValueError(f"{TARGET_COL} not found in final prediction file.")

    if RAW_PROB_COL not in df.columns:
        raise ValueError(f"{RAW_PROB_COL} not found in final prediction file.")

    if SCREENING_PRED_COL not in df.columns:
        df[SCREENING_PRED_COL] = (
            df[RAW_PROB_COL].astype(float) >= SCREENING_THRESHOLD
        ).astype(int)

    df["true_label"] = df[TARGET_COL].astype(int)
    df["prediction_label"] = df[SCREENING_PRED_COL].astype(int)

    df["confusion_group"] = np.select(
        [
            (df["true_label"] == 1) & (df["prediction_label"] == 1),
            (df["true_label"] == 0) & (df["prediction_label"] == 1),
            (df["true_label"] == 1) & (df["prediction_label"] == 0),
            (df["true_label"] == 0) & (df["prediction_label"] == 0),
        ],
        [
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
        ],
        default="unknown",
    )

    return df


def build_confusion_summary(df):
    y_true = df["true_label"].to_numpy()
    y_pred = df["prediction_label"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    total = len(df)

    rows = [
        {
            "group": "true_positive",
            "count": int(tp),
            "percentage_of_test": float(tp / total),
            "meaning": "At-risk adolescent correctly flagged by the screening model.",
        },
        {
            "group": "false_positive",
            "count": int(fp),
            "percentage_of_test": float(fp / total),
            "meaning": "Not-at-risk adolescent flagged for review.",
        },
        {
            "group": "false_negative",
            "count": int(fn),
            "percentage_of_test": float(fn / total),
            "meaning": "At-risk adolescent missed by the screening model.",
        },
        {
            "group": "true_negative",
            "count": int(tn),
            "percentage_of_test": float(tn / total),
            "meaning": "Not-at-risk adolescent correctly not flagged.",
        },
    ]

    return pd.DataFrame(rows)


def build_probability_summary(df):
    prob_cols = [RAW_PROB_COL]

    if CALIBRATED_PROB_COL in df.columns:
        prob_cols.append(CALIBRATED_PROB_COL)

    rows = []

    for group_name, group in df.groupby("confusion_group"):
        row = {
            "confusion_group": group_name,
            "count": int(len(group)),
        }

        for col in prob_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_median"] = float(group[col].median())
            row[f"{col}_min"] = float(group[col].min())
            row[f"{col}_max"] = float(group[col].max())

        rows.append(row)

    return pd.DataFrame(rows).sort_values("confusion_group").reset_index(drop=True)


def build_risk_band_summary(df):
    if RISK_BAND_COL not in df.columns:
        return pd.DataFrame()

    rows = []

    for group_name, group in df.groupby("confusion_group"):
        counts = group[RISK_BAND_COL].value_counts(dropna=False).to_dict()

        row = {
            "confusion_group": group_name,
            "count": int(len(group)),
            "low": int(counts.get("low", 0)),
            "watchlist": int(counts.get("watchlist", 0)),
            "elevated": int(counts.get("elevated", 0)),
            "high": int(counts.get("high", 0)),
        }

        rows.append(row)

    return pd.DataFrame(rows).sort_values("confusion_group").reset_index(drop=True)


def choose_features_for_error_analysis(feature_list):
    if SHAP_IMPORTANCE_PATH.exists():
        shap_df = pd.read_csv(SHAP_IMPORTANCE_PATH)

        if "feature_name" in shap_df.columns and "mean_abs_shap" in shap_df.columns:
            top_features = (
                shap_df.sort_values("mean_abs_shap", ascending=False)["feature_name"]
                .dropna()
                .astype(str)
                .head(20)
                .tolist()
            )

            return [feature for feature in top_features if feature in feature_list]

    preferred = [
        "RSES6",
        "C39a",
        "CESD6",
        "Weekly_Internet_time2",
        "C38a_R",
        "sns_hours_per_sns_day",
        "C40a",
        "CESD5",
        "RSES8",
        "RSES5",
        "sns_30day_avg_daily_hours",
        "Weekly_SNS_time2",
        "cesd_effort_concentration_mean",
        "cesd_affective_mean",
        "rses_negative_statement_mean_raw",
    ]

    selected = [feature for feature in preferred if feature in feature_list]

    if len(selected) == 0:
        selected = feature_list[:20]

    return selected


def build_group_feature_summary(df, selected_features):
    rows = []

    for group_name, group in df.groupby("confusion_group"):
        for feature in selected_features:
            if feature not in group.columns:
                continue

            values = pd.to_numeric(group[feature], errors="coerce").dropna()

            if len(values) == 0:
                rows.append(
                    {
                        "confusion_group": group_name,
                        "feature_name": feature,
                        "count_non_missing": 0,
                        "mean": np.nan,
                        "median": np.nan,
                        "std": np.nan,
                        "q25": np.nan,
                        "q75": np.nan,
                        "min": np.nan,
                        "max": np.nan,
                    }
                )
                continue

            rows.append(
                {
                    "confusion_group": group_name,
                    "feature_name": feature,
                    "count_non_missing": int(len(values)),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "q25": float(values.quantile(0.25)),
                    "q75": float(values.quantile(0.75)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )

    return pd.DataFrame(rows)


def safe_standardized_difference(group_a, group_b):
    group_a = pd.to_numeric(group_a, errors="coerce").dropna()
    group_b = pd.to_numeric(group_b, errors="coerce").dropna()

    if len(group_a) < 2 or len(group_b) < 2:
        return np.nan

    mean_a = group_a.mean()
    mean_b = group_b.mean()

    var_a = group_a.var(ddof=1)
    var_b = group_b.var(ddof=1)

    pooled_sd = np.sqrt((var_a + var_b) / 2)

    if pooled_sd == 0 or np.isnan(pooled_sd):
        return np.nan

    return float((mean_a - mean_b) / pooled_sd)


def build_error_contrast_tables(df, selected_features):
    contrasts = [
        ("false_negative_vs_true_positive", "false_negative", "true_positive"),
        ("false_positive_vs_true_negative", "false_positive", "true_negative"),
        ("false_negative_vs_true_negative", "false_negative", "true_negative"),
        ("false_positive_vs_true_positive", "false_positive", "true_positive"),
    ]

    rows = []

    for contrast_name, group_a_name, group_b_name in contrasts:
        group_a = df[df["confusion_group"] == group_a_name]
        group_b = df[df["confusion_group"] == group_b_name]

        for feature in selected_features:
            if feature not in df.columns:
                continue

            values_a = pd.to_numeric(group_a[feature], errors="coerce")
            values_b = pd.to_numeric(group_b[feature], errors="coerce")

            group_a_count = int(values_a.notna().sum())
            group_b_count = int(values_b.notna().sum())

            if group_a_count > 0:
                group_a_mean = float(values_a.mean())
            else:
                group_a_mean = np.nan

            if group_b_count > 0:
                group_b_mean = float(values_b.mean())
            else:
                group_b_mean = np.nan

            if group_a_count > 0 and group_b_count > 0:
                mean_difference = float(group_a_mean - group_b_mean)
            else:
                mean_difference = np.nan

            row = {
                "contrast": contrast_name,
                "group_a": group_a_name,
                "group_b": group_b_name,
                "feature_name": feature,
                "group_a_count": group_a_count,
                "group_b_count": group_b_count,
                "group_a_mean": group_a_mean,
                "group_b_mean": group_b_mean,
                "mean_difference_group_a_minus_group_b": mean_difference,
                "standardized_difference": safe_standardized_difference(values_a, values_b),
            }

            rows.append(row)

    contrast_df = pd.DataFrame(rows)

    if len(contrast_df) > 0:
        contrast_df["abs_standardized_difference"] = (
            contrast_df["standardized_difference"].abs()
        )
        contrast_df = contrast_df.sort_values(
            by=["contrast", "abs_standardized_difference"],
            ascending=[True, False],
        ).reset_index(drop=True)

    return contrast_df


def build_top_error_cases(df):
    rows = []

    case_specs = [
        ("highest_probability_false_positives", "false_positive", False),
        ("lowest_probability_false_positives", "false_positive", True),
        ("highest_probability_false_negatives", "false_negative", False),
        ("lowest_probability_false_negatives", "false_negative", True),
        ("highest_probability_true_positives", "true_positive", False),
        ("lowest_probability_true_positives", "true_positive", True),
    ]

    for case_type, group_name, ascending in case_specs:
        group = df[df["confusion_group"] == group_name].copy()

        if len(group) == 0:
            continue

        group = group.sort_values(RAW_PROB_COL, ascending=ascending).head(20)

        for _, row in group.iterrows():
            output_row = {
                "case_type": case_type,
                "confusion_group": group_name,
                "true_label": int(row["true_label"]),
                "screening_prediction": int(row["prediction_label"]),
                "model_probability": float(row[RAW_PROB_COL]),
            }

            if CALIBRATED_PROB_COL in row.index:
                output_row["final_calibrated_probability"] = float(
                    row[CALIBRATED_PROB_COL]
                )

            if RISK_BAND_COL in row.index:
                output_row["final_risk_band"] = row[RISK_BAND_COL]

            if "source_row_id" in row.index:
                output_row["source_row_id"] = row["source_row_id"]

            rows.append(output_row)

    return pd.DataFrame(rows)


def build_old_vs_final_comparison(final_df):
    if not OLD_BASELINE_PRED_PATH.exists():
        return pd.DataFrame()

    old_df = pd.read_csv(OLD_BASELINE_PRED_PATH)

    if TARGET_COL not in old_df.columns or RAW_PROB_COL not in old_df.columns:
        return pd.DataFrame()

    if "source_row_id" in final_df.columns and "source_row_id" in old_df.columns:
        join_cols = ["source_row_id"]
        final_temp = final_df.copy()
        old_temp = old_df.copy()
    else:
        final_temp = final_df.copy()
        old_temp = old_df.copy()
        final_temp["_row_order"] = np.arange(len(final_temp))
        old_temp["_row_order"] = np.arange(len(old_temp))
        join_cols = ["_row_order"]

    old_threshold = (
        old_temp["selected_threshold"].iloc[0]
        if "selected_threshold" in old_temp.columns
        else 0.53
    )

    old_temp["old_prediction"] = (
        old_temp[RAW_PROB_COL].astype(float) >= float(old_threshold)
    ).astype(int)

    old_temp["old_true_label"] = old_temp[TARGET_COL].astype(int)

    merged = final_temp.merge(
        old_temp[join_cols + ["old_prediction", "old_true_label"]],
        on=join_cols,
        how="left",
    )

    merged["old_confusion_group"] = np.select(
        [
            (merged["old_true_label"] == 1) & (merged["old_prediction"] == 1),
            (merged["old_true_label"] == 0) & (merged["old_prediction"] == 1),
            (merged["old_true_label"] == 1) & (merged["old_prediction"] == 0),
            (merged["old_true_label"] == 0) & (merged["old_prediction"] == 0),
        ],
        [
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
        ],
        default="unknown",
    )

    transition_df = (
        merged.groupby(["old_confusion_group", "confusion_group"])
        .size()
        .reset_index(name="count")
        .rename(
            columns={
                "old_confusion_group": "old_baseline_group",
                "confusion_group": "final_model_group",
            }
        )
        .sort_values(
            by=["old_baseline_group", "final_model_group"],
            ascending=[True, True],
        )
        .reset_index(drop=True)
    )

    return transition_df


def create_plots(confusion_summary, probability_summary, group_feature_summary):
    try:
        import matplotlib.pyplot as plt

        plot_df = confusion_summary.copy()

        plt.figure(figsize=(8, 5))
        plt.bar(plot_df["group"], plot_df["count"])
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Count")
        plt.title("Final model confusion groups at screening threshold 0.30")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "01_confusion_group_counts.png", dpi=200)
        plt.close()

        if f"{RAW_PROB_COL}_mean" in probability_summary.columns:
            plt.figure(figsize=(8, 5))
            plt.bar(
                probability_summary["confusion_group"],
                probability_summary[f"{RAW_PROB_COL}_mean"],
            )
            plt.xticks(rotation=30, ha="right")
            plt.ylabel("Mean raw model probability")
            plt.title("Mean model probability by confusion group")
            plt.tight_layout()
            plt.savefig(
                FIGURE_DIR / "02_mean_probability_by_confusion_group.png",
                dpi=200,
            )
            plt.close()

        if len(group_feature_summary) > 0:
            top_features = (
                group_feature_summary["feature_name"]
                .drop_duplicates()
                .head(10)
                .tolist()
            )

            plot_df = group_feature_summary[
                group_feature_summary["feature_name"].isin(top_features)
            ].copy()

            pivot = plot_df.pivot_table(
                index="feature_name",
                columns="confusion_group",
                values="mean",
                aggfunc="mean",
            )

            for group_name in pivot.columns:
                plt.figure(figsize=(9, 5))
                temp = pivot[group_name].dropna().sort_values().tail(10)
                plt.barh(temp.index, temp.values)
                plt.xlabel("Mean feature value")
                plt.ylabel("Feature")
                plt.title(f"Top feature means for {group_name}")
                plt.tight_layout()
                plt.savefig(
                    FIGURE_DIR / f"03_feature_means_{group_name}.png",
                    dpi=200,
                )
                plt.close()

    except Exception as exc:
        print(f"Could not create plots: {exc}")


def main():
    df = prepare_predictions()
    feature_list = load_feature_list()

    selected_features = choose_features_for_error_analysis(feature_list)

    confusion_summary = build_confusion_summary(df)
    probability_summary = build_probability_summary(df)
    risk_band_summary = build_risk_band_summary(df)
    group_feature_summary = build_group_feature_summary(df, selected_features)
    contrast_df = build_error_contrast_tables(df, selected_features)
    top_cases_df = build_top_error_cases(df)
    old_vs_final_df = build_old_vs_final_comparison(df)

    confusion_path = OUTPUT_DIR / "01_confusion_group_summary.csv"
    probability_path = OUTPUT_DIR / "02_probability_summary_by_confusion_group.csv"
    risk_band_path = OUTPUT_DIR / "03_risk_band_summary_by_confusion_group.csv"
    feature_summary_path = OUTPUT_DIR / "04_feature_summary_by_confusion_group.csv"
    contrast_path = OUTPUT_DIR / "05_error_group_feature_contrasts.csv"
    top_cases_path = OUTPUT_DIR / "06_top_error_cases_by_probability.csv"
    old_vs_final_path = OUTPUT_DIR / "07_old_baseline_vs_final_group_transition.csv"

    confusion_summary.to_csv(confusion_path, index=False)
    probability_summary.to_csv(probability_path, index=False)
    risk_band_summary.to_csv(risk_band_path, index=False)
    group_feature_summary.to_csv(feature_summary_path, index=False)
    contrast_df.to_csv(contrast_path, index=False)
    top_cases_df.to_csv(top_cases_path, index=False)
    old_vs_final_df.to_csv(old_vs_final_path, index=False)

    create_plots(confusion_summary, probability_summary, group_feature_summary)

    metadata = {
        "final_predictions_path": str(FINAL_PRED_PATH),
        "old_baseline_predictions_path": str(OLD_BASELINE_PRED_PATH),
        "feature_list_path": str(FEATURE_LIST_PATH),
        "shap_importance_path": str(SHAP_IMPORTANCE_PATH),
        "target_col": TARGET_COL,
        "screening_threshold": SCREENING_THRESHOLD,
        "selected_features_for_error_analysis": selected_features,
        "outputs": {
            "confusion_summary": str(confusion_path),
            "probability_summary": str(probability_path),
            "risk_band_summary": str(risk_band_path),
            "feature_summary": str(feature_summary_path),
            "feature_contrasts": str(contrast_path),
            "top_error_cases": str(top_cases_path),
            "old_vs_final_transition": str(old_vs_final_path),
        },
    }

    metadata_path = OUTPUT_DIR / "08_final_error_analysis_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary_path = OUTPUT_DIR / "09_final_error_analysis_summary.txt"

    lines = []
    lines.append("Final error analysis complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append(f"Figure folder: {FIGURE_DIR}")
    lines.append("")
    lines.append("Confusion group summary:")
    lines.append(confusion_summary.to_string(index=False))
    lines.append("")
    lines.append("Probability summary:")
    lines.append(probability_summary.to_string(index=False))
    lines.append("")
    lines.append("Risk band summary:")

    if len(risk_band_summary) > 0:
        lines.append(risk_band_summary.to_string(index=False))
    else:
        lines.append("Risk band column not found.")

    lines.append("")
    lines.append("Top false-negative vs true-positive feature contrasts:")
    fn_tp = contrast_df[
        contrast_df["contrast"] == "false_negative_vs_true_positive"
    ].head(15)
    lines.append(fn_tp.to_string(index=False))

    lines.append("")
    lines.append("Top false-positive vs true-negative feature contrasts:")
    fp_tn = contrast_df[
        contrast_df["contrast"] == "false_positive_vs_true_negative"
    ].head(15)
    lines.append(fp_tn.to_string(index=False))

    lines.append("")
    lines.append("Old baseline vs final model group transitions:")

    if len(old_vs_final_df) > 0:
        lines.append(old_vs_final_df.to_string(index=False))
    else:
        lines.append("Old baseline comparison not available.")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Final error analysis complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Figure folder: {FIGURE_DIR}")
    print("")
    print("Confusion group summary:")
    print(confusion_summary.to_string(index=False))
    print("")
    print("Probability summary:")
    print(probability_summary.to_string(index=False))
    print("")
    print("Risk band summary:")

    if len(risk_band_summary) > 0:
        print(risk_band_summary.to_string(index=False))
    else:
        print("Risk band column not found.")

    print("")
    print("Top false-negative vs true-positive feature contrasts:")
    print(
        contrast_df[
            contrast_df["contrast"] == "false_negative_vs_true_positive"
        ]
        .head(15)
        .to_string(index=False)
    )

    print("")
    print("Top false-positive vs true-negative feature contrasts:")
    print(
        contrast_df[
            contrast_df["contrast"] == "false_positive_vs_true_negative"
        ]
        .head(15)
        .to_string(index=False)
    )

    print("")
    print("Old baseline vs final model group transitions:")

    if len(old_vs_final_df) > 0:
        print(old_vs_final_df.to_string(index=False))
    else:
        print("Old baseline comparison not available.")


if __name__ == "__main__":
    main()