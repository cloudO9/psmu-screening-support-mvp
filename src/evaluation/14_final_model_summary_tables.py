from pathlib import Path
import json
import pandas as pd


FINAL_MODEL_NAME = "CatBoost"
FINAL_MODEL_VERSION = "catboost_undersample_not_at_risk_3_to_1_ratio_class_weight"

FINAL_FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_SNS_time2",
    "SNS_use",
    "Age",
    "Gender",
    "RSES_sum",
    "CESD_sum",
]

FINAL_CLASSIFICATION_THRESHOLD = 0.56

FINAL_RISK_BANDS = [
    {
        "risk_band": "Low risk",
        "calibrated_probability_rule": "isotonic_probability < 0.10",
        "interpretation": "The student shows a lower estimated risk profile based on the model probability.",
    },
    {
        "risk_band": "Medium risk",
        "calibrated_probability_rule": "0.10 <= isotonic_probability < 0.20",
        "interpretation": "The student shows some indicators associated with at-risk cases.",
    },
    {
        "risk_band": "High risk",
        "calibrated_probability_rule": "isotonic_probability >= 0.20",
        "interpretation": "The student shows a higher estimated risk profile and may require closer attention.",
    },
]


def get_project_root():








    return Path(__file__).resolve().parents[2]


def read_csv_if_exists(path):
    if path.exists():
        return pd.read_csv(path)
    return None


def read_json_if_exists(path):
    if path.exists():
        with open(path, "r") as file:
            return json.load(file)
    return None


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def get_final_catboost_test_result(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "final_test_evaluation_best_catboost"
        / "final_test_comparison_with_previous_catboost.csv"
    )

    df = read_csv_if_exists(path)

    if df is None:
        raise FileNotFoundError(f"Final CatBoost comparison file not found: {path}")

    final_row = df[df["model_version"] == FINAL_MODEL_VERSION].copy()

    if len(final_row) == 0:
        raise ValueError("Final CatBoost model row was not found in final test comparison file.")

    return final_row.iloc[0].to_dict()


def get_ensemble_comparison(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "soft_voting_ensemble_experiment"
        / "final_comparison_catboost_vs_selected_ensemble.csv"
    )

    return read_csv_if_exists(path)


def get_calibration_summary(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "probability_calibration_final_catboost"
        / "calibration_summary.csv"
    )

    return read_csv_if_exists(path)


def get_risk_band_diagnostics(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "probability_calibration_final_catboost"
        / "risk_band_candidate_diagnostics.csv"
    )

    return read_csv_if_exists(path)


def get_validation_comparison(project_root):
    path = (
        project_root
        / "outputs"
        / "tables"
        / "supervisor_task_07_model_validation_comparison"
        / "04_clean_screening_model_comparison_table.csv"
    )

    return read_csv_if_exists(path)


def create_final_model_decision_table(final_test_result):
    rows = [
        {
            "item": "Final model family",
            "decision": FINAL_MODEL_NAME,
            "reason": "CatBoost gave the best validation screening performance and remained stronger than XGBoost, Random Forest, and the tested ensemble for the project objective.",
        },
        {
            "item": "Final model version",
            "decision": FINAL_MODEL_VERSION,
            "reason": "This version used the best balancing setup selected from validation experiments.",
        },
        {
            "item": "Feature set",
            "decision": "All 8 combined features",
            "reason": "Reduced feature sets did not clearly improve validation performance, so the full combined feature set was retained.",
        },
        {
            "item": "Training balancing method",
            "decision": "Undersample not-at-risk class to 3:1",
            "reason": "The at-risk class was the minority class, so the not-at-risk class was reduced during training only.",
        },
        {
            "item": "Class weighting",
            "decision": "Ratio-based class weight after sampling",
            "reason": "After 3:1 undersampling, the positive class weight was 3.0, giving higher importance to the at-risk class during training.",
        },
        {
            "item": "Classification threshold",
            "decision": FINAL_CLASSIFICATION_THRESHOLD,
            "reason": "The threshold was selected using validation performance under the recall-oriented screening rule.",
        },
        {
            "item": "App probability output",
            "decision": "Isotonic calibrated probability",
            "reason": "Isotonic calibration improved probability calibration and is more suitable for risk-band display.",
        },
        {
            "item": "Final test precision",
            "decision": round(float(final_test_result["precision"]), 6),
            "reason": "Precision shows the proportion of predicted at-risk students who were actually at risk.",
        },
        {
            "item": "Final test recall",
            "decision": round(float(final_test_result["recall"]), 6),
            "reason": "Recall shows the proportion of truly at-risk students detected by the model.",
        },
        {
            "item": "Final test F1-score",
            "decision": round(float(final_test_result["f1_score"]), 6),
            "reason": "F1-score summarises the balance between precision and recall.",
        },
        {
            "item": "Final test ROC-AUC",
            "decision": round(float(final_test_result["roc_auc"]), 6),
            "reason": "ROC-AUC measures overall ranking ability across thresholds.",
        },
        {
            "item": "Final test PR-AUC",
            "decision": round(float(final_test_result["average_precision_pr_auc"]), 6),
            "reason": "PR-AUC is important because the at-risk class is rare.",
        },
    ]

    return pd.DataFrame(rows)


def create_final_test_metrics_table(final_test_result, ensemble_comparison_df):
    rows = []

    rows.append({
        "model": "Final CatBoost",
        "threshold": final_test_result["threshold"],
        "accuracy": final_test_result["accuracy"],
        "precision": final_test_result["precision"],
        "recall": final_test_result["recall"],
        "f1_score": final_test_result["f1_score"],
        "roc_auc": final_test_result["roc_auc"],
        "pr_auc": final_test_result["average_precision_pr_auc"],
        "true_negatives": int(final_test_result["true_negatives"]),
        "false_positives": int(final_test_result["false_positives"]),
        "false_negatives": int(final_test_result["false_negatives"]),
        "true_positives": int(final_test_result["true_positives"]),
        "decision": "selected_final_model",
    })

    if ensemble_comparison_df is not None:
        ensemble_rows = ensemble_comparison_df[
            ensemble_comparison_df["model_version"].astype(str).str.contains("ensemble", case=False, na=False)
        ]

        for _, row in ensemble_rows.iterrows():
            rows.append({
                "model": row["model_version"],
                "threshold": row["threshold"],
                "accuracy": row["accuracy"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1_score": row["f1_score"],
                "roc_auc": row["roc_auc"],
                "pr_auc": row["average_precision_pr_auc"],
                "true_negatives": int(row["true_negatives"]),
                "false_positives": int(row["false_positives"]),
                "false_negatives": int(row["false_negatives"]),
                "true_positives": int(row["true_positives"]),
                "decision": "not_selected",
            })

    df = pd.DataFrame(rows)

    numeric_cols = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc",
    ]

    for col in numeric_cols:
        df[col] = df[col].astype(float).round(6)

    return df


def create_risk_band_table(risk_band_diagnostics_df):
    risk_band_df = pd.DataFrame(FINAL_RISK_BANDS)

    if risk_band_diagnostics_df is None:
        return risk_band_df

    candidate_b = risk_band_diagnostics_df[
        risk_band_diagnostics_df["banding_version"] == "candidate_b"
    ].copy()

    if len(candidate_b) == 0:
        return risk_band_df

    rename_map = {
        "low": "Low risk",
        "medium": "Medium risk",
        "high": "High risk",
    }

    candidate_b["risk_band"] = candidate_b["risk_band"].map(rename_map)

    candidate_b = candidate_b[[
        "risk_band",
        "count",
        "observed_at_risk_count",
        "observed_at_risk_rate",
    ]].copy()

    merged_df = risk_band_df.merge(
        candidate_b,
        on="risk_band",
        how="left",
    )

    return merged_df


def create_supervisor_task_completion_table():
    rows = [
        {
            "supervisor_task": "Check class weights used",
            "status": "completed",
            "evidence": "Class-weight audit generated. CatBoost used ratio-based weights; final balancing model used positive class weight 3.0 after 3:1 undersampling.",
        },
        {
            "supervisor_task": "Check data points after balancing or augmentation",
            "status": "completed",
            "evidence": "Balancing count tables were generated for undersampling and oversampling strategies.",
        },
        {
            "supervisor_task": "Check CatBoost combined precision",
            "status": "completed",
            "evidence": "Final CatBoost precision was checked on validation and test sets.",
        },
        {
            "supervisor_task": "Try undersampling",
            "status": "completed",
            "evidence": "Multiple not-at-risk undersampling ratios were tested, including 2:1, 3:1, 4:1, 5:1, and 6:1.",
        },
        {
            "supervisor_task": "Balance the dataset",
            "status": "completed",
            "evidence": "Sampling was applied only to the training set. Validation and test sets were kept unchanged.",
        },
        {
            "supervisor_task": "Try XGBoost",
            "status": "completed",
            "evidence": "XGBoost experiments were completed using the same combined features and selected balancing strategies.",
        },
        {
            "supervisor_task": "Try Random Forest",
            "status": "completed",
            "evidence": "Random Forest experiments were completed separately using the same combined features and selected balancing strategies.",
        },
        {
            "supervisor_task": "Try ensembling",
            "status": "completed",
            "evidence": "Soft-voting ensemble was tested using CatBoost, XGBoost, and Random Forest probabilities.",
        },
        {
            "supervisor_task": "Data processing audit",
            "status": "completed",
            "evidence": "Target creation, leakage, missing values, feature set, and split consistency were checked.",
        },
        {
            "supervisor_task": "Feature selection",
            "status": "completed",
            "evidence": "Feature inspection, mutual information, CatBoost importance, permutation importance, and reduced feature-set experiments were completed.",
        },
        {
            "supervisor_task": "Probability calibration for app output",
            "status": "completed",
            "evidence": "Sigmoid and isotonic calibration were tested. Isotonic calibrated probabilities were selected for risk-band display.",
        },
    ]

    return pd.DataFrame(rows)


def create_workflow_summary_table():
    rows = [
        {
            "stage": 1,
            "step_name": "Baseline audit",
            "main_output": "Class distribution, class weights, balancing counts, precision check.",
            "decision": "Dataset is highly imbalanced; class weighting and sampling are justified.",
        },
        {
            "stage": 2,
            "step_name": "Data processing audit",
            "main_output": "Target rule verified, leakage check passed, split consistency verified.",
            "decision": "Proceed with modelling experiments.",
        },
        {
            "stage": 3,
            "step_name": "Feature inspection",
            "main_output": "Feature ranking and feature-set candidates generated.",
            "decision": "Do not remove features without validation testing.",
        },
        {
            "stage": 4,
            "step_name": "Feature-set experiments",
            "main_output": "All 8 combined features compared against reduced feature sets.",
            "decision": "Keep all 8 combined features.",
        },
        {
            "stage": 5,
            "step_name": "CatBoost balancing experiments",
            "main_output": "Class weighting, undersampling, and oversampling compared.",
            "decision": "3:1 not-at-risk undersampling with ratio weight selected.",
        },
        {
            "stage": 6,
            "step_name": "XGBoost and Random Forest",
            "main_output": "Separate comparison models trained and validated.",
            "decision": "Neither model outperformed CatBoost.",
        },
        {
            "stage": 7,
            "step_name": "Model validation comparison",
            "main_output": "CatBoost, XGBoost, and Random Forest validation results compared.",
            "decision": "CatBoost remained the best validation model.",
        },
        {
            "stage": 8,
            "step_name": "Final CatBoost test evaluation",
            "main_output": "Best CatBoost evaluated on test set.",
            "decision": "CatBoost became the final classifier.",
        },
        {
            "stage": 9,
            "step_name": "Soft-voting ensemble",
            "main_output": "Ensemble tested against final CatBoost.",
            "decision": "Ensemble was not selected because CatBoost had better recall and PR-AUC.",
        },
        {
            "stage": 10,
            "step_name": "Additional CatBoost tuning",
            "main_output": "Tuning tested under best balancing setup.",
            "decision": "Did not improve enough to replace Step 5 best CatBoost.",
        },
        {
            "stage": 11,
            "step_name": "Additional undersampling ratios",
            "main_output": "2:1, 4:1, and 6:1 ratios tested.",
            "decision": "3:1 ratio-weight CatBoost remained best.",
        },
        {
            "stage": 13,
            "step_name": "Probability calibration",
            "main_output": "Uncalibrated, sigmoid, and isotonic probabilities compared.",
            "decision": "Use isotonic probability for app risk bands.",
        },
    ]

    return pd.DataFrame(rows)


def create_summary_text(
    output_folder,
    final_model_decision_df,
    final_test_metrics_df,
    risk_band_df,
):
    final_metrics = final_test_metrics_df[
        final_test_metrics_df["decision"] == "selected_final_model"
    ].iloc[0]

    lines = []

    lines.append("STEP 14 FINAL MODEL SUMMARY")
    lines.append("")
    lines.append("Final selected model:")
    lines.append(f"- Model: {FINAL_MODEL_NAME}")
    lines.append(f"- Version: {FINAL_MODEL_VERSION}")
    lines.append(f"- Classification threshold: {FINAL_CLASSIFICATION_THRESHOLD}")
    lines.append("")
    lines.append("Final selected features:")
    for feature in FINAL_FEATURES:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append("Final test performance:")
    lines.append(f"- Accuracy: {final_metrics['accuracy']}")
    lines.append(f"- Precision: {final_metrics['precision']}")
    lines.append(f"- Recall: {final_metrics['recall']}")
    lines.append(f"- F1-score: {final_metrics['f1_score']}")
    lines.append(f"- ROC-AUC: {final_metrics['roc_auc']}")
    lines.append(f"- PR-AUC: {final_metrics['pr_auc']}")
    lines.append(f"- True positives: {final_metrics['true_positives']}")
    lines.append(f"- False positives: {final_metrics['false_positives']}")
    lines.append(f"- False negatives: {final_metrics['false_negatives']}")
    lines.append(f"- True negatives: {final_metrics['true_negatives']}")

    lines.append("")
    lines.append("Risk-band decision:")
    lines.append("Use isotonic calibrated probability for low, medium, and high risk display.")
    for _, row in risk_band_df.iterrows():
        line = f"- {row['risk_band']}: {row['calibrated_probability_rule']}"
        if "observed_at_risk_rate" in risk_band_df.columns and pd.notna(row.get("observed_at_risk_rate")):
            line += f" | observed test at-risk rate: {round(float(row['observed_at_risk_rate']), 6)}"
        lines.append(line)

    lines.append("")
    lines.append("Final interpretation:")
    lines.append("The final system remains a binary screening tool, not a diagnostic system. The risk bands are probability-based app outputs and do not change the training task into three-class classification.")
    lines.append("")
    lines.append(f"Final summary tables saved to: {output_folder}")

    summary_path = output_folder / "step14_final_model_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    output_folder = (
        project_root
        / "outputs"
        / "tables"
        / "final_model_summary"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    final_test_result = get_final_catboost_test_result(project_root)
    ensemble_comparison_df = get_ensemble_comparison(project_root)
    calibration_summary_df = get_calibration_summary(project_root)
    risk_band_diagnostics_df = get_risk_band_diagnostics(project_root)
    validation_comparison_df = get_validation_comparison(project_root)

    final_model_decision_df = create_final_model_decision_table(final_test_result)
    final_test_metrics_df = create_final_test_metrics_table(
        final_test_result=final_test_result,
        ensemble_comparison_df=ensemble_comparison_df,
    )
    risk_band_df = create_risk_band_table(risk_band_diagnostics_df)
    supervisor_task_df = create_supervisor_task_completion_table()
    workflow_summary_df = create_workflow_summary_table()

    final_model_decision_df.to_csv(
        output_folder / "01_final_model_decision_table.csv",
        index=False,
    )

    final_test_metrics_df.to_csv(
        output_folder / "02_final_test_metrics_comparison.csv",
        index=False,
    )

    risk_band_df.to_csv(
        output_folder / "03_final_risk_band_logic.csv",
        index=False,
    )

    supervisor_task_df.to_csv(
        output_folder / "04_supervisor_task_completion_table.csv",
        index=False,
    )

    workflow_summary_df.to_csv(
        output_folder / "05_final_modelling_workflow_summary.csv",
        index=False,
    )

    if validation_comparison_df is not None:
        validation_comparison_df.to_csv(
            output_folder / "06_validation_model_family_comparison.csv",
            index=False,
        )

    if calibration_summary_df is not None:
        calibration_summary_df.to_csv(
            output_folder / "07_probability_calibration_summary.csv",
            index=False,
        )

    final_summary_json = {
        "final_model_name": FINAL_MODEL_NAME,
        "final_model_version": FINAL_MODEL_VERSION,
        "final_features": FINAL_FEATURES,
        "classification_threshold": FINAL_CLASSIFICATION_THRESHOLD,
        "risk_bands": FINAL_RISK_BANDS,
        "final_test_result": final_test_result,
    }

    save_json(
        final_summary_json,
        output_folder / "08_final_model_summary.json",
    )

    summary_path = create_summary_text(
        output_folder=output_folder,
        final_model_decision_df=final_model_decision_df,
        final_test_metrics_df=final_test_metrics_df,
        risk_band_df=risk_band_df,
    )

    print("\nSTEP 14 COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\n1. Final model decision table")
    print(final_model_decision_df.to_string(index=False))

    print("\n2. Final test metrics comparison")
    print(final_test_metrics_df.to_string(index=False))

    print("\n3. Final risk-band logic")
    print(risk_band_df.to_string(index=False))

    print("\n4. Supervisor task completion table")
    print(supervisor_task_df.to_string(index=False))

    print("\n5. Final modelling workflow summary")
    print(workflow_summary_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Proceed to Step 15: final model explainability using CatBoost feature importance and SHAP.")


if __name__ == "__main__":
    main()