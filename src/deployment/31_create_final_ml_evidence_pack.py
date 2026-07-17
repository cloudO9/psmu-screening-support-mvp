from pathlib import Path
import json
import shutil
import pandas as pd
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "final_ml_evidence_pack"

MODEL_DIR = OUTPUT_ROOT / "01_model_artifacts"
TABLE_DIR = OUTPUT_ROOT / "02_key_tables"
FIGURE_DIR = OUTPUT_ROOT / "03_key_figures"
SPEC_DIR = OUTPUT_ROOT / "04_specs"
NOTE_DIR = OUTPUT_ROOT / "05_notes"
INDEX_DIR = OUTPUT_ROOT / "06_index"

for folder in [MODEL_DIR, TABLE_DIR, FIGURE_DIR, SPEC_DIR, NOTE_DIR, INDEX_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


ITEMS_TO_COPY = [
    {
        "category": "model_artifact",
        "source": "outputs/models/final_selected_model/final_selected_catboost_model.cbm",
        "destination_folder": MODEL_DIR,
        "description": "Final selected CatBoost model file.",
        "required": True,
    },
    {
        "category": "model_artifact",
        "source": "outputs/models/final_selected_model/final_selected_feature_list.csv",
        "destination_folder": MODEL_DIR,
        "description": "Final 38-feature list in required model input order.",
        "required": True,
    },
    {
        "category": "model_artifact",
        "source": "outputs/models/final_selected_model/final_model_metadata.json",
        "destination_folder": MODEL_DIR,
        "description": "Final model metadata.",
        "required": True,
    },
    {
        "category": "model_artifact",
        "source": "outputs/models/final_selected_model/final_threshold_config.json",
        "destination_folder": MODEL_DIR,
        "description": "Final threshold configuration.",
        "required": True,
    },
    {
        "category": "model_artifact",
        "source": "outputs/models/final_selected_model/final_calibration_config.json",
        "destination_folder": MODEL_DIR,
        "description": "Final sigmoid calibration configuration.",
        "required": True,
    },
    {
        "category": "final_metrics",
        "source": "outputs/tables/final_selected_model_artifacts/01_final_selected_threshold_metrics.csv",
        "destination_folder": TABLE_DIR,
        "description": "Final threshold metrics for screening and balanced thresholds.",
        "required": True,
    },
    {
        "category": "final_metrics",
        "source": "outputs/tables/final_expanded_model/02_final_model_comparison_compact.csv",
        "destination_folder": TABLE_DIR,
        "description": "Old baseline versus final expanded model comparison.",
        "required": True,
    },
    {
        "category": "final_metrics",
        "source": "outputs/tables/final_expanded_model/03_final_test_metrics_only.csv",
        "destination_folder": TABLE_DIR,
        "description": "Final untouched test metrics.",
        "required": True,
    },
    {
        "category": "threshold_analysis",
        "source": "outputs/tables/threshold_operating_point_analysis/04_selected_operating_points_applied_to_test.csv",
        "destination_folder": TABLE_DIR,
        "description": "Validation-selected thresholds applied to test.",
        "required": True,
    },
    {
        "category": "calibration",
        "source": "outputs/tables/final_calibration/01_calibration_metrics.csv",
        "destination_folder": TABLE_DIR,
        "description": "Uncalibrated, sigmoid and isotonic calibration comparison.",
        "required": True,
    },
    {
        "category": "calibration",
        "source": "outputs/tables/final_selected_model_artifacts/06_final_sigmoid_risk_band_summary.csv",
        "destination_folder": TABLE_DIR,
        "description": "Final sigmoid risk-band summary.",
        "required": True,
    },
    {
        "category": "explainability",
        "source": "outputs/tables/final_explainability/01_prediction_values_change_importance.csv",
        "destination_folder": TABLE_DIR,
        "description": "CatBoost feature importance.",
        "required": True,
    },
    {
        "category": "explainability",
        "source": "outputs/tables/final_explainability/03_global_shap_importance_test.csv",
        "destination_folder": TABLE_DIR,
        "description": "Global SHAP importance on test set.",
        "required": True,
    },
    {
        "category": "explainability",
        "source": "outputs/tables/final_explainability/04_shap_direction_summary_test.csv",
        "destination_folder": TABLE_DIR,
        "description": "SHAP direction summary.",
        "required": True,
    },
    {
        "category": "error_analysis",
        "source": "outputs/tables/final_error_analysis/01_confusion_group_summary.csv",
        "destination_folder": TABLE_DIR,
        "description": "Final confusion group summary.",
        "required": True,
    },
    {
        "category": "error_analysis",
        "source": "outputs/tables/final_error_analysis/05_error_group_feature_contrasts.csv",
        "destination_folder": TABLE_DIR,
        "description": "Feature contrasts for false positives and false negatives.",
        "required": True,
    },
    {
        "category": "fairness",
        "source": "outputs/tables/final_subgroup_fairness/05_test_gender_and_age_metrics_compact.csv",
        "destination_folder": TABLE_DIR,
        "description": "Compact test subgroup fairness metrics.",
        "required": True,
    },
    {
        "category": "fairness",
        "source": "outputs/tables/final_subgroup_fairness/02_subgroup_metric_gap_summary.csv",
        "destination_folder": TABLE_DIR,
        "description": "Subgroup metric gap summary.",
        "required": True,
    },
    {
        "category": "questionnaire_mapping",
        "source": "outputs/tables/final_questionnaire/01_final_model_feature_input_mapping.csv",
        "destination_folder": TABLE_DIR,
        "description": "Final model feature to questionnaire/backend input mapping.",
        "required": True,
    },
    {
        "category": "questionnaire_mapping",
        "source": "outputs/tables/final_questionnaire/02_base_questionnaire_inputs.csv",
        "destination_folder": TABLE_DIR,
        "description": "Base questionnaire inputs required by future frontend.",
        "required": True,
    },
    {
        "category": "questionnaire_mapping",
        "source": "outputs/tables/final_questionnaire/03_engineered_feature_backend_requirements.csv",
        "destination_folder": TABLE_DIR,
        "description": "Engineered feature requirements for backend.",
        "required": True,
    },
    {
        "category": "spec",
        "source": "outputs/specs/model_prediction_contract.md",
        "destination_folder": SPEC_DIR,
        "description": "Backend prediction contract in markdown.",
        "required": True,
    },
    {
        "category": "spec",
        "source": "outputs/specs/model_prediction_contract.json",
        "destination_folder": SPEC_DIR,
        "description": "Backend prediction contract in JSON.",
        "required": True,
    },
    {
        "category": "spec",
        "source": "outputs/specs/sample_prediction_request.json",
        "destination_folder": SPEC_DIR,
        "description": "Sample backend prediction request.",
        "required": True,
    },
    {
        "category": "spec",
        "source": "outputs/specs/sample_prediction_response.json",
        "destination_folder": SPEC_DIR,
        "description": "Sample backend prediction response.",
        "required": True,
    },
    {
        "category": "note",
        "source": "outputs/notes/final_model_selection_decision.md",
        "destination_folder": NOTE_DIR,
        "description": "Final model selection decision note.",
        "required": True,
    },
    {
        "category": "note",
        "source": "outputs/notes/final_screening_threshold_decision.md",
        "destination_folder": NOTE_DIR,
        "description": "Final screening threshold decision note.",
        "required": True,
    },
    {
        "category": "note",
        "source": "outputs/notes/final_calibration_decision.md",
        "destination_folder": NOTE_DIR,
        "description": "Final calibration decision note.",
        "required": True,
    },
    {
        "category": "figure",
        "source": "outputs/figures/final_explainability/01_catboost_feature_importance_top20.png",
        "destination_folder": FIGURE_DIR,
        "description": "Top 20 CatBoost feature importance figure.",
        "required": False,
    },
    {
        "category": "figure",
        "source": "outputs/figures/final_explainability/02_global_shap_importance_top20.png",
        "destination_folder": FIGURE_DIR,
        "description": "Top 20 SHAP importance figure.",
        "required": False,
    },
    {
        "category": "figure",
        "source": "outputs/figures/final_calibration/02_reliability_sigmoid_test.png",
        "destination_folder": FIGURE_DIR,
        "description": "Sigmoid test reliability diagram.",
        "required": False,
    },
    {
        "category": "figure",
        "source": "outputs/figures/final_error_analysis/01_confusion_group_counts.png",
        "destination_folder": FIGURE_DIR,
        "description": "Final confusion group count figure.",
        "required": False,
    },
]


def copy_item(item):
    source_path = PROJECT_ROOT / item["source"]
    destination_folder = item["destination_folder"]
    destination_path = destination_folder / source_path.name

    result = {
        "category": item["category"],
        "description": item["description"],
        "source": str(source_path),
        "destination": str(destination_path),
        "required": bool(item["required"]),
        "exists": source_path.exists(),
        "copied": False,
        "status": "",
    }

    if not source_path.exists():
        if item["required"]:
            result["status"] = "missing_required"
        else:
            result["status"] = "missing_optional"
        return result

    shutil.copy2(source_path, destination_path)
    result["copied"] = True
    result["status"] = "copied"

    return result


def read_csv_if_exists(relative_path):
    path = PROJECT_ROOT / relative_path

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def build_final_decision_summary():
    threshold_metrics = read_csv_if_exists(
        "outputs/tables/final_selected_model_artifacts/01_final_selected_threshold_metrics.csv"
    )

    calibration_metrics = read_csv_if_exists(
        "outputs/tables/final_calibration/01_calibration_metrics.csv"
    )

    fairness_metrics = read_csv_if_exists(
        "outputs/tables/final_subgroup_fairness/05_test_gender_and_age_metrics_compact.csv"
    )

    lines = []

    lines.append("# Final ML Evidence Pack")
    lines.append("")
    lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Final selected model")
    lines.append("")
    lines.append("- Model: tuned CatBoost Run 22")
    lines.append("- Feature set: combined_item_level_no_sums")
    lines.append("- Feature count: 38")
    lines.append("- Training strategy: 5:1 training-only undersampling")
    lines.append("- Class weight mode: sqrt ratio weight")
    lines.append("- Primary screening threshold: raw probability >= 0.30")
    lines.append("- Balanced comparison threshold: raw probability >= 0.42")
    lines.append("- Final calibration method: sigmoid")
    lines.append("")
    lines.append("## Final test performance")
    lines.append("")

    if len(threshold_metrics) > 0:
        test_rows = threshold_metrics[threshold_metrics["split"] == "test"].copy()

        for _, row in test_rows.iterrows():
            lines.append(f"### {row['threshold_type']}")
            lines.append("")
            lines.append(f"- Threshold: {row['threshold']}")
            lines.append(f"- Accuracy: {row['accuracy']:.4f}")
            lines.append(f"- Precision: {row['precision']:.4f}")
            lines.append(f"- Recall: {row['recall']:.4f}")
            lines.append(f"- F1: {row['f1']:.4f}")
            lines.append(f"- F2: {row['f2']:.4f}")
            lines.append(f"- ROC-AUC: {row['roc_auc']:.4f}")
            lines.append(f"- PR-AUC: {row['pr_auc']:.4f}")
            lines.append(f"- TN: {int(row['tn'])}")
            lines.append(f"- FP: {int(row['fp'])}")
            lines.append(f"- FN: {int(row['fn'])}")
            lines.append(f"- TP: {int(row['tp'])}")
            lines.append("")
    else:
        lines.append("Threshold metrics file was not found.")
        lines.append("")

    lines.append("## Calibration decision")
    lines.append("")
    lines.append(
        "Sigmoid calibration was selected for calibrated probability and risk-band display because it generalised better than isotonic calibration on the test set."
    )
    lines.append("")

    if len(calibration_metrics) > 0:
        sigmoid_test = calibration_metrics[
            (calibration_metrics["split"] == "test")
            & (calibration_metrics["calibration_method"] == "sigmoid")
        ]

        if len(sigmoid_test) > 0:
            row = sigmoid_test.iloc[0]
            lines.append("- Test sigmoid Brier score: " + f"{row['brier_score']:.4f}")
            lines.append("- Test sigmoid log loss: " + f"{row['log_loss']:.4f}")
            lines.append("- Test sigmoid ECE: " + f"{row['ece_10_bins']:.4f}")
            lines.append("")

    lines.append("## Explainability")
    lines.append("")
    lines.append(
        "Final explainability was completed using CatBoost feature importance and SHAP analysis on the test set."
    )
    lines.append(
        "The top features included depressive symptom items, self-esteem items, internet use, social media use, and engineered usage features."
    )
    lines.append("")
    lines.append("## Error analysis")
    lines.append("")
    lines.append(
        "Final error analysis was completed at the screening threshold of 0.30. False negatives generally had weaker usage and psychosocial signals than true positives. False positives tended to show higher social media or internet use and lower self-esteem patterns than true negatives."
    )
    lines.append("")
    lines.append("## Subgroup fairness")
    lines.append("")

    if len(fairness_metrics) > 0:
        overall = fairness_metrics[
            (fairness_metrics["split"] == "test")
            & (fairness_metrics["subgroup_variable"] == "overall")
        ]

        if len(overall) > 0:
            row = overall.iloc[0]
            lines.append(f"- Overall test recall: {row['recall_sensitivity']:.4f}")
            lines.append(f"- Overall test precision: {row['precision']:.4f}")
            lines.append(f"- Overall false positive rate: {row['false_positive_rate']:.4f}")
            lines.append(f"- Overall false negative rate: {row['false_negative_rate']:.4f}")
            lines.append("")

    lines.append(
        "Subgroup results should be interpreted descriptively because some subgroup positive counts are small."
    )
    lines.append("")
    lines.append("## Deployment readiness")
    lines.append("")
    lines.append(
        "The ML evidence, model artefacts, questionnaire mapping, and backend prediction contract are complete. The remaining work is frontend/backend implementation, UI integration, validation of questionnaire wording and feature formulas, and deployment testing."
    )
    lines.append("")
    lines.append("## Important safety note")
    lines.append("")
    lines.append(
        "This model is not diagnostic. It should be used only as a screening-support tool with human review."
    )

    return "\n".join(lines)


def build_file_inventory(copy_results):
    rows = []

    for result in copy_results:
        rows.append(result)

    return pd.DataFrame(rows)


def main():
    copy_results = []

    for item in ITEMS_TO_COPY:
        result = copy_item(item)
        copy_results.append(result)

    inventory_df = build_file_inventory(copy_results)

    inventory_path = INDEX_DIR / "file_inventory.csv"
    inventory_df.to_csv(inventory_path, index=False)

    copied_only_path = INDEX_DIR / "copied_files_only.csv"
    inventory_df[inventory_df["copied"] == True].to_csv(copied_only_path, index=False)

    missing_path = INDEX_DIR / "missing_files.csv"
    inventory_df[inventory_df["copied"] == False].to_csv(missing_path, index=False)

    summary_text = build_final_decision_summary()

    readme_path = OUTPUT_ROOT / "README_final_ml_evidence_pack.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    machine_summary = {
        "generated_at": datetime.now().isoformat(),
        "project_root": str(PROJECT_ROOT),
        "evidence_pack_folder": str(OUTPUT_ROOT),
        "final_model": "final_tuned_catboost_run22",
        "feature_set": "combined_item_level_no_sums",
        "feature_count": 38,
        "primary_screening_threshold": 0.30,
        "balanced_comparison_threshold": 0.42,
        "calibration_method": "sigmoid",
        "copied_file_count": int(inventory_df["copied"].sum()),
        "missing_required_count": int((inventory_df["status"] == "missing_required").sum()),
        "missing_optional_count": int((inventory_df["status"] == "missing_optional").sum()),
        "remaining_work": [
            "Frontend implementation",
            "Backend API implementation",
            "Questionnaire wording and codebook review",
            "Engineered feature formula verification for deployment",
            "UI integration",
            "Deployment testing",
        ],
    }

    machine_summary_path = INDEX_DIR / "machine_readable_summary.json"
    with open(machine_summary_path, "w", encoding="utf-8") as f:
        json.dump(machine_summary, f, indent=2)

    print("Final ML evidence pack created.")
    print(f"Evidence pack folder: {OUTPUT_ROOT}")
    print("")
    print("Index files:")
    print(f"1. {inventory_path}")
    print(f"2. {copied_only_path}")
    print(f"3. {missing_path}")
    print(f"4. {machine_summary_path}")
    print(f"5. {readme_path}")
    print("")
    print("Summary:")
    print(f"Files copied: {machine_summary['copied_file_count']}")
    print(f"Missing required files: {machine_summary['missing_required_count']}")
    print(f"Missing optional files: {machine_summary['missing_optional_count']}")
    print("")
    if machine_summary["missing_required_count"] > 0:
        print("Warning: Some required files are missing. Check missing_files.csv.")
    else:
        print("All required evidence files were found.")
    print("")
    print("Remaining work:")
    for item in machine_summary["remaining_work"]:
        print(f"- {item}")


if __name__ == "__main__":
    main()