from pathlib import Path
import pandas as pd


SCREENING_RULE = "recall_65"


def get_project_root():








    return Path(__file__).resolve().parents[2]


def read_required_csv(path, label):
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")

    return pd.read_csv(path)


def prepare_catboost_summary(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_balancing_experiments"
        / "catboost_balancing_experiment_summary.csv"
    )

    df = read_required_csv(path, "CatBoost summary")

    df = df.copy()
    df["model_family"] = "CatBoost"
    df["model_name"] = "catboost"
    df["source_file"] = str(path)

    return df


def prepare_xgboost_summary(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "xgboost_experiments"
        / "xgboost_experiment_summary.csv"
    )

    df = read_required_csv(path, "XGBoost summary")

    df = df.copy()
    df["model_family"] = "XGBoost"
    df["source_file"] = str(path)

    return df


def prepare_random_forest_summary(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "random_forest_experiments"
        / "random_forest_experiment_summary.csv"
    )

    df = read_required_csv(path, "Random Forest summary")

    df = df.copy()
    df["model_family"] = "Random Forest"
    df["source_file"] = str(path)

    return df


def standardise_summary_columns(df):





    required_columns = [
        "model_family",
        "model_name",
        "experiment_name",
        "sampling_method",
        "sampling_ratio",
        "class_weight_method",
        "sampled_not_at_risk_count",
        "sampled_at_risk_count",
        "sampled_total_count",
        "sampled_at_risk_percentage",
        "validation_roc_auc",
        "validation_pr_auc",
        "threshold_0_50_precision",
        "threshold_0_50_recall",
        "threshold_0_50_f1",
        "best_f1_threshold",
        "best_f1_precision",
        "best_f1_recall",
        "best_f1_score",
        "recall_70_rule_threshold",
        "recall_70_rule_precision",
        "recall_70_rule_recall",
        "recall_70_rule_f1",
        "recall_65_rule_threshold",
        "recall_65_rule_precision",
        "recall_65_rule_recall",
        "recall_65_rule_f1",
        "recall_60_rule_threshold",
        "recall_60_rule_precision",
        "recall_60_rule_recall",
        "recall_60_rule_f1",
        "source_file",
    ]

    for col in required_columns:
        if col not in df.columns:
            df[col] = None

    return df[required_columns].copy()


def select_best_by_model_family(combined_df):











    best_rows = []

    for model_family in combined_df["model_family"].unique():
        family_df = combined_df[combined_df["model_family"] == model_family].copy()

        best_row = family_df.sort_values(
            [
                "recall_65_rule_f1",
                "recall_65_rule_precision",
                "validation_pr_auc",
                "validation_roc_auc",
            ],
            ascending=[False, False, False, False],
        ).iloc[0]

        best_rows.append(best_row)

    best_df = pd.DataFrame(best_rows)

    best_df = best_df.sort_values(
        [
            "recall_65_rule_f1",
            "recall_65_rule_precision",
            "validation_pr_auc",
            "validation_roc_auc",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    best_df["rank_by_screening_rule"] = range(1, len(best_df) + 1)

    return best_df


def select_overall_top_models(combined_df, top_n=10):
    top_df = combined_df.sort_values(
        [
            "recall_65_rule_f1",
            "recall_65_rule_precision",
            "validation_pr_auc",
            "validation_roc_auc",
        ],
        ascending=[False, False, False, False],
    ).head(top_n).reset_index(drop=True)

    top_df["overall_rank_by_screening_rule"] = range(1, len(top_df) + 1)

    return top_df


def create_screening_comparison_table(best_by_family_df):
    columns = [
        "rank_by_screening_rule",
        "model_family",
        "experiment_name",
        "sampling_method",
        "sampling_ratio",
        "class_weight_method",
        "sampled_not_at_risk_count",
        "sampled_at_risk_count",
        "sampled_total_count",
        "validation_roc_auc",
        "validation_pr_auc",
        "recall_65_rule_threshold",
        "recall_65_rule_precision",
        "recall_65_rule_recall",
        "recall_65_rule_f1",
    ]

    table = best_by_family_df[columns].copy()

    rename_map = {
        "rank_by_screening_rule": "rank",
        "model_family": "model",
        "experiment_name": "best_validation_experiment",
        "sampling_method": "sampling",
        "sampling_ratio": "sampling_ratio",
        "class_weight_method": "class_weight",
        "sampled_not_at_risk_count": "train_not_at_risk_after_sampling",
        "sampled_at_risk_count": "train_at_risk_after_sampling",
        "sampled_total_count": "train_total_after_sampling",
        "validation_roc_auc": "validation_roc_auc",
        "validation_pr_auc": "validation_pr_auc",
        "recall_65_rule_threshold": "selected_validation_threshold",
        "recall_65_rule_precision": "validation_precision",
        "recall_65_rule_recall": "validation_recall",
        "recall_65_rule_f1": "validation_f1",
    }

    table = table.rename(columns=rename_map)

    return table


def create_summary_text(output_folder, best_by_family_df, top_models_df):
    best_model = best_by_family_df.iloc[0]

    lines = []

    lines.append("STEP 7 MODEL VALIDATION COMPARISON SUMMARY")
    lines.append("")
    lines.append("Purpose:")
    lines.append("This comparison combines validation results from CatBoost, XGBoost, and Random Forest.")
    lines.append("")
    lines.append("Important methodological note:")
    lines.append("This comparison uses validation results only. The test set is still not used.")
    lines.append("")
    lines.append("Selection rule:")
    lines.append("Models are ranked using the recall >= 0.65 screening rule, prioritising F1-score, then precision, then PR-AUC, then ROC-AUC.")
    lines.append("")
    lines.append("Best validation model:")
    lines.append(f"- Model: {best_model['model_family']}")
    lines.append(f"- Experiment: {best_model['experiment_name']}")
    lines.append(f"- Threshold: {best_model['recall_65_rule_threshold']}")
    lines.append(f"- Precision: {best_model['recall_65_rule_precision']}")
    lines.append(f"- Recall: {best_model['recall_65_rule_recall']}")
    lines.append(f"- F1-score: {best_model['recall_65_rule_f1']}")
    lines.append(f"- ROC-AUC: {best_model['validation_roc_auc']}")
    lines.append(f"- PR-AUC: {best_model['validation_pr_auc']}")
    lines.append("")
    lines.append("Best model from each family:")
    for _, row in best_by_family_df.iterrows():
        lines.append(
            f"- {row['model_family']}: {row['experiment_name']} | "
            f"threshold={row['recall_65_rule_threshold']}, "
            f"precision={row['recall_65_rule_precision']}, "
            f"recall={row['recall_65_rule_recall']}, "
            f"F1={row['recall_65_rule_f1']}, "
            f"PR-AUC={row['validation_pr_auc']}"
        )

    lines.append("")
    lines.append("Interpretation:")
    lines.append("If CatBoost remains the highest-ranked model, it should remain the main candidate before any ensemble experiment.")
    lines.append("Ensembling should only be tested if it has a clear validation-stage justification.")
    lines.append("")
    lines.append(f"Tables saved to: {output_folder}")

    summary_path = output_folder / "step7_model_validation_comparison_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    output_folder = (
        project_root
        / "outputs"
        / "tables"
        / "supervisor_task_07_model_validation_comparison"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    catboost_df = prepare_catboost_summary(project_root)
    xgboost_df = prepare_xgboost_summary(project_root)
    random_forest_df = prepare_random_forest_summary(project_root)

    catboost_df = standardise_summary_columns(catboost_df)
    xgboost_df = standardise_summary_columns(xgboost_df)
    random_forest_df = standardise_summary_columns(random_forest_df)

    combined_df = pd.concat(
        [
            catboost_df,
            xgboost_df,
            random_forest_df,
        ],
        ignore_index=True,
    )

    combined_df = combined_df.sort_values(
        [
            "recall_65_rule_f1",
            "recall_65_rule_precision",
            "validation_pr_auc",
            "validation_roc_auc",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    best_by_family_df = select_best_by_model_family(combined_df)
    top_models_df = select_overall_top_models(combined_df, top_n=10)
    screening_table_df = create_screening_comparison_table(best_by_family_df)

    combined_df.to_csv(
        output_folder / "01_all_validation_experiments_combined.csv",
        index=False,
    )

    best_by_family_df.to_csv(
        output_folder / "02_best_model_from_each_family.csv",
        index=False,
    )

    top_models_df.to_csv(
        output_folder / "03_top_10_validation_models.csv",
        index=False,
    )

    screening_table_df.to_csv(
        output_folder / "04_clean_screening_model_comparison_table.csv",
        index=False,
    )

    summary_path = create_summary_text(
        output_folder,
        best_by_family_df,
        top_models_df,
    )

    print("\nSTEP 7 COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\n1. Clean screening comparison table")
    print(screening_table_df.to_string(index=False))

    print("\n2. Top 10 validation models")
    print(top_models_df[[
        "overall_rank_by_screening_rule",
        "model_family",
        "experiment_name",
        "validation_roc_auc",
        "validation_pr_auc",
        "recall_65_rule_threshold",
        "recall_65_rule_precision",
        "recall_65_rule_recall",
        "recall_65_rule_f1",
    ]].to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Decide whether an ensemble is justified. If not, move the best validation model to final test evaluation.")


if __name__ == "__main__":
    main()
    