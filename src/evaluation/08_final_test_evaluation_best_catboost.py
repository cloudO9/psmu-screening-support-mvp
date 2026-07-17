from pathlib import Path
import json
import pandas as pd
import joblib

from catboost import Pool

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


TARGET_COL = "target_at_risk"

FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_SNS_time2",
    "SNS_use",
    "Age",
    "Gender",
    "RSES_sum",
    "CESD_sum",
]

CATEGORICAL_FEATURES = ["Gender"]

SELECTED_MODEL_NAME = "catboost_undersample_not_at_risk_3_to_1_ratio_class_weight"

SELECTED_TEST_THRESHOLD = 0.56


def get_project_root():








    return Path(__file__).resolve().parents[2]


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def prepare_test_pool(test_df):
    X_test = test_df[FEATURES].copy()
    y_test = test_df[TARGET_COL].astype(int).copy()

    X_test["Gender"] = X_test["Gender"].astype(str)

    test_pool = Pool(
        data=X_test,
        label=y_test,
        cat_features=CATEGORICAL_FEATURES,
    )

    return X_test, y_test, test_pool


def evaluate_at_threshold(y_true, y_probability, threshold):
    y_pred = (y_probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "predicted_at_risk": int(tp + fp),
        "actual_at_risk": int(tp + fn),
    }


def create_prediction_table(test_df, y_probability, threshold):
    prediction_df = test_df.copy()

    prediction_df["predicted_probability_at_risk"] = y_probability
    prediction_df["selected_threshold"] = threshold
    prediction_df["predicted_at_risk"] = (
        prediction_df["predicted_probability_at_risk"] >= threshold
    ).astype(int)

    prediction_df["prediction_result"] = "not_evaluated"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 1) & (prediction_df["predicted_at_risk"] == 1),
        "prediction_result"
    ] = "true_positive"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 0) & (prediction_df["predicted_at_risk"] == 0),
        "prediction_result"
    ] = "true_negative"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 0) & (prediction_df["predicted_at_risk"] == 1),
        "prediction_result"
    ] = "false_positive"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 1) & (prediction_df["predicted_at_risk"] == 0),
        "prediction_result"
    ] = "false_negative"

    return prediction_df


def create_comparison_with_previous_final_model(project_root):







    previous_result_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_combined_tuned_final_threshold"
        / "final_threshold_results.json"
    )

    if not previous_result_path.exists():
        return None

    with open(previous_result_path, "r") as file:
        previous_results = json.load(file)

    previous_screening_result = previous_results["screening_threshold"]

    previous_row = {
        "model_version": "previous_catboost_original_ratio_weight_threshold_0_45",
        "threshold": previous_screening_result["chosen_threshold"],
        "accuracy": previous_screening_result["accuracy"],
        "precision": previous_screening_result["precision"],
        "recall": previous_screening_result["recall"],
        "f1_score": previous_screening_result["f1_score"],
        "roc_auc": previous_screening_result["roc_auc"],
        "average_precision_pr_auc": None,
        "true_negatives": previous_screening_result["confusion_matrix"][0][0],
        "false_positives": previous_screening_result["confusion_matrix"][0][1],
        "false_negatives": previous_screening_result["confusion_matrix"][1][0],
        "true_positives": previous_screening_result["confusion_matrix"][1][1],
    }

    return previous_row


def create_final_summary_text(
    output_folder,
    selected_result,
    default_result,
    previous_result,
):
    lines = []

    lines.append("STEP 8 FINAL TEST EVALUATION SUMMARY")
    lines.append("")
    lines.append("Selected model:")
    lines.append(SELECTED_MODEL_NAME)
    lines.append("")
    lines.append("Selected features:")
    for feature in FEATURES:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append("Methodological note:")
    lines.append("The model and threshold were selected using validation results. The test set was used only for final evaluation.")
    lines.append("")
    lines.append("Final selected threshold test result:")
    lines.append(f"- Threshold: {selected_result['threshold']}")
    lines.append(f"- Accuracy: {selected_result['accuracy']}")
    lines.append(f"- Precision: {selected_result['precision']}")
    lines.append(f"- Recall: {selected_result['recall']}")
    lines.append(f"- F1-score: {selected_result['f1_score']}")
    lines.append(f"- ROC-AUC: {selected_result['roc_auc']}")
    lines.append(f"- PR-AUC: {selected_result['average_precision_pr_auc']}")
    lines.append(f"- True positives: {selected_result['true_positives']}")
    lines.append(f"- False positives: {selected_result['false_positives']}")
    lines.append(f"- False negatives: {selected_result['false_negatives']}")
    lines.append(f"- True negatives: {selected_result['true_negatives']}")

    lines.append("")
    lines.append("Default threshold 0.50 test result:")
    lines.append(f"- Precision: {default_result['precision']}")
    lines.append(f"- Recall: {default_result['recall']}")
    lines.append(f"- F1-score: {default_result['f1_score']}")

    if previous_result is not None:
        lines.append("")
        lines.append("Previous final CatBoost comparison:")
        lines.append(f"- Previous threshold: {previous_result['threshold']}")
        lines.append(f"- Previous precision: {previous_result['precision']}")
        lines.append(f"- Previous recall: {previous_result['recall']}")
        lines.append(f"- Previous F1-score: {previous_result['f1_score']}")
        lines.append("")
        lines.append("Interpretation:")
        lines.append("Compare the new selected model against the previous final CatBoost model before deciding the final deployment model.")
    else:
        lines.append("")
        lines.append("Previous final CatBoost result was not found, so no previous-model comparison was included.")

    summary_path = output_folder / "step8_final_test_evaluation_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    test_path = project_root / "data" / "processed" / "shared_splits" / "test.csv"

    model_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_balancing_experiments"
        / "undersample_not_at_risk_3_to_1_ratio_class_weight"
        / "model.joblib"
    )

    output_folder = (
        project_root
        / "outputs"
        / "models"
        / "final_test_evaluation_best_catboost"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Selected CatBoost model not found: {model_path}")

    test_df = pd.read_csv(test_path)

    model = joblib.load(model_path)

    X_test, y_test, test_pool = prepare_test_pool(test_df)

    test_probabilities = model.predict_proba(test_pool)[:, 1]

    roc_auc = roc_auc_score(y_test, test_probabilities)
    pr_auc = average_precision_score(y_test, test_probabilities)

    selected_threshold_result = evaluate_at_threshold(
        y_true=y_test,
        y_probability=test_probabilities,
        threshold=SELECTED_TEST_THRESHOLD,
    )

    selected_threshold_result["roc_auc"] = float(roc_auc)
    selected_threshold_result["average_precision_pr_auc"] = float(pr_auc)

    default_threshold_result = evaluate_at_threshold(
        y_true=y_test,
        y_probability=test_probabilities,
        threshold=0.50,
    )

    default_threshold_result["roc_auc"] = float(roc_auc)
    default_threshold_result["average_precision_pr_auc"] = float(pr_auc)

    prediction_df = create_prediction_table(
        test_df=test_df,
        y_probability=test_probabilities,
        threshold=SELECTED_TEST_THRESHOLD,
    )

    prediction_df.to_csv(
        output_folder / "test_predictions_selected_catboost.csv",
        index=False,
    )

    final_results = {
        "model_name": SELECTED_MODEL_NAME,
        "model_path": str(model_path),
        "test_path": str(test_path),
        "features": FEATURES,
        "selected_threshold_from_validation": SELECTED_TEST_THRESHOLD,
        "test_result_selected_threshold": selected_threshold_result,
        "test_result_default_threshold_0_50": default_threshold_result,
    }

    save_json(
        final_results,
        output_folder / "final_test_results_selected_catboost.json",
    )

    selected_result_row = {
        "model_version": SELECTED_MODEL_NAME,
        **selected_threshold_result,
    }

    default_result_row = {
        "model_version": "same_model_default_threshold_0_50",
        **default_threshold_result,
    }

    previous_result_row = create_comparison_with_previous_final_model(project_root)

    comparison_rows = [
        selected_result_row,
        default_result_row,
    ]

    if previous_result_row is not None:
        comparison_rows.append(previous_result_row)

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df.to_csv(
        output_folder / "final_test_comparison_with_previous_catboost.csv",
        index=False,
    )

    summary_path = create_final_summary_text(
        output_folder=output_folder,
        selected_result=selected_threshold_result,
        default_result=default_threshold_result,
        previous_result=previous_result_row,
    )

    print("\nSTEP 8 COMPLETED")
    print("\nSelected model:")
    print(SELECTED_MODEL_NAME)

    print("\nModel path:")
    print(model_path)

    print("\nSaved outputs to:")
    print(output_folder)

    print("\nFinal test result at selected validation threshold")
    print(pd.DataFrame([selected_threshold_result]).to_string(index=False))

    print("\nTest result at default threshold 0.50")
    print(pd.DataFrame([default_threshold_result]).to_string(index=False))

    print("\nComparison with previous final CatBoost if available")
    print(comparison_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Review whether this selected CatBoost model becomes the final model. Then decide whether an ensemble experiment is still necessary.")


if __name__ == "__main__":
    main()