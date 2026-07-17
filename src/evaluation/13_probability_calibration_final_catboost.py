from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib

from catboost import Pool

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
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

FINAL_CATBOOST_MODEL_NAME = "catboost_undersample_not_at_risk_3_to_1_ratio_class_weight"

CURRENT_FINAL_THRESHOLD = 0.56


def get_project_root():








    return Path(__file__).resolve().parents[2]


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def prepare_catboost_pool(df):
    X = df[FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()

    X["Gender"] = X["Gender"].astype(str)

    pool = Pool(
        data=X,
        label=y,
        cat_features=CATEGORICAL_FEATURES,
    )

    return X, y, pool


def safe_log_loss(y_true, y_probability):
    clipped_probability = np.clip(y_probability, 1e-6, 1 - 1e-6)
    return log_loss(y_true, clipped_probability, labels=[0, 1])


def calculate_expected_calibration_error(y_true, y_probability, n_bins=10):





    y_true = np.asarray(y_true)
    y_probability = np.asarray(y_probability)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    rows = []

    for bin_index in range(n_bins):
        lower = bin_edges[bin_index]
        upper = bin_edges[bin_index + 1]

        if bin_index == n_bins - 1:
            in_bin = (y_probability >= lower) & (y_probability <= upper)
        else:
            in_bin = (y_probability >= lower) & (y_probability < upper)

        bin_count = int(in_bin.sum())

        if bin_count == 0:
            rows.append({
                "bin_index": bin_index + 1,
                "lower_bound": lower,
                "upper_bound": upper,
                "count": 0,
                "mean_predicted_probability": np.nan,
                "observed_at_risk_rate": np.nan,
                "absolute_gap": np.nan,
            })
            continue

        mean_predicted_probability = float(y_probability[in_bin].mean())
        observed_at_risk_rate = float(y_true[in_bin].mean())
        absolute_gap = abs(mean_predicted_probability - observed_at_risk_rate)

        ece += (bin_count / len(y_true)) * absolute_gap

        rows.append({
            "bin_index": bin_index + 1,
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "count": bin_count,
            "mean_predicted_probability": round(mean_predicted_probability, 6),
            "observed_at_risk_rate": round(observed_at_risk_rate, 6),
            "absolute_gap": round(absolute_gap, 6),
        })

    return float(ece), pd.DataFrame(rows)


def evaluate_probability_quality(y_true, y_probability):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
        "brier_score": float(brier_score_loss(y_true, y_probability)),
        "log_loss": float(safe_log_loss(y_true, y_probability)),
    }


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


def find_best_thresholds(y_true, y_probability):
    threshold_values = np.round(np.arange(0.01, 0.991, 0.01), 2)

    rows = []

    for threshold in threshold_values:
        rows.append(
            evaluate_at_threshold(
                y_true=y_true,
                y_probability=y_probability,
                threshold=threshold,
            )
        )

    threshold_df = pd.DataFrame(rows)

    best_f1_row = threshold_df.sort_values(
        ["f1_score", "recall", "precision"],
        ascending=[False, False, False],
    ).iloc[0]

    recall_70_candidates = threshold_df[threshold_df["recall"] >= 0.70].copy()

    if len(recall_70_candidates) > 0:
        best_recall_70_row = recall_70_candidates.sort_values(
            ["f1_score", "precision", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]
    else:
        best_recall_70_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False],
        ).iloc[0]

    recall_65_candidates = threshold_df[threshold_df["recall"] >= 0.65].copy()

    if len(recall_65_candidates) > 0:
        best_recall_65_row = recall_65_candidates.sort_values(
            ["f1_score", "precision", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]
    else:
        best_recall_65_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False],
        ).iloc[0]

    recall_60_candidates = threshold_df[threshold_df["recall"] >= 0.60].copy()

    if len(recall_60_candidates) > 0:
        best_recall_60_row = recall_60_candidates.sort_values(
            ["f1_score", "precision", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]
    else:
        best_recall_60_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False],
        ).iloc[0]

    return (
        threshold_df,
        best_f1_row.to_dict(),
        best_recall_70_row.to_dict(),
        best_recall_65_row.to_dict(),
        best_recall_60_row.to_dict(),
    )


def fit_calibration_models(validation_raw_probability, y_validation):
    calibration_models = {}

    sigmoid_model = LogisticRegression(
        solver="lbfgs",
        random_state=42,
    )

    sigmoid_model.fit(
        validation_raw_probability.reshape(-1, 1),
        y_validation,
    )

    calibration_models["sigmoid"] = sigmoid_model

    isotonic_model = IsotonicRegression(
        out_of_bounds="clip",
    )

    isotonic_model.fit(
        validation_raw_probability,
        y_validation,
    )

    calibration_models["isotonic"] = isotonic_model

    return calibration_models


def apply_calibration(method_name, raw_probability, calibration_models):
    if method_name == "uncalibrated":
        return raw_probability

    if method_name == "sigmoid":
        return calibration_models["sigmoid"].predict_proba(
            raw_probability.reshape(-1, 1)
        )[:, 1]

    if method_name == "isotonic":
        return calibration_models["isotonic"].predict(raw_probability)

    raise ValueError(f"Unknown calibration method: {method_name}")


def evaluate_calibration_method(
    method_name,
    y_validation,
    validation_probability,
    y_test,
    test_probability,
    output_folder,
):
    validation_quality = evaluate_probability_quality(
        y_true=y_validation,
        y_probability=validation_probability,
    )

    test_quality = evaluate_probability_quality(
        y_true=y_test,
        y_probability=test_probability,
    )

    validation_ece, validation_ece_bins = calculate_expected_calibration_error(
        y_true=y_validation,
        y_probability=validation_probability,
        n_bins=10,
    )

    test_ece, test_ece_bins = calculate_expected_calibration_error(
        y_true=y_test,
        y_probability=test_probability,
        n_bins=10,
    )

    validation_quality["expected_calibration_error"] = validation_ece
    test_quality["expected_calibration_error"] = test_ece

    (
        validation_threshold_df,
        validation_best_f1,
        validation_recall_70,
        validation_recall_65,
        validation_recall_60,
    ) = find_best_thresholds(
        y_true=y_validation,
        y_probability=validation_probability,
    )

    selected_threshold = validation_recall_65["threshold"]

    test_selected_threshold_result = evaluate_at_threshold(
        y_true=y_test,
        y_probability=test_probability,
        threshold=selected_threshold,
    )

    test_selected_threshold_result["roc_auc"] = test_quality["roc_auc"]
    test_selected_threshold_result["pr_auc"] = test_quality["pr_auc"]
    test_selected_threshold_result["brier_score"] = test_quality["brier_score"]
    test_selected_threshold_result["log_loss"] = test_quality["log_loss"]
    test_selected_threshold_result["expected_calibration_error"] = test_quality["expected_calibration_error"]

    method_folder = output_folder / method_name
    method_folder.mkdir(parents=True, exist_ok=True)

    validation_threshold_df.to_csv(
        method_folder / "validation_threshold_search.csv",
        index=False,
    )

    validation_ece_bins.to_csv(
        method_folder / "validation_calibration_bins.csv",
        index=False,
    )

    test_ece_bins.to_csv(
        method_folder / "test_calibration_bins.csv",
        index=False,
    )

    method_result = {
        "calibration_method": method_name,
        "validation_probability_quality": validation_quality,
        "test_probability_quality": test_quality,
        "validation_best_f1_threshold": validation_best_f1,
        "validation_best_precision_with_recall_at_least_0_70": validation_recall_70,
        "validation_best_precision_with_recall_at_least_0_65": validation_recall_65,
        "validation_best_precision_with_recall_at_least_0_60": validation_recall_60,
        "test_result_using_validation_recall_65_threshold": test_selected_threshold_result,
    }

    save_json(
        method_result,
        method_folder / "calibration_method_result.json",
    )

    summary_row = {
        "calibration_method": method_name,

        "validation_roc_auc": round(validation_quality["roc_auc"], 6),
        "validation_pr_auc": round(validation_quality["pr_auc"], 6),
        "validation_brier_score": round(validation_quality["brier_score"], 6),
        "validation_log_loss": round(validation_quality["log_loss"], 6),
        "validation_expected_calibration_error": round(validation_quality["expected_calibration_error"], 6),

        "validation_recall_65_threshold": round(validation_recall_65["threshold"], 2),
        "validation_recall_65_precision": round(validation_recall_65["precision"], 6),
        "validation_recall_65_recall": round(validation_recall_65["recall"], 6),
        "validation_recall_65_f1": round(validation_recall_65["f1_score"], 6),

        "test_roc_auc": round(test_quality["roc_auc"], 6),
        "test_pr_auc": round(test_quality["pr_auc"], 6),
        "test_brier_score": round(test_quality["brier_score"], 6),
        "test_log_loss": round(test_quality["log_loss"], 6),
        "test_expected_calibration_error": round(test_quality["expected_calibration_error"], 6),

        "test_selected_threshold": round(selected_threshold, 2),
        "test_accuracy": round(test_selected_threshold_result["accuracy"], 6),
        "test_precision": round(test_selected_threshold_result["precision"], 6),
        "test_recall": round(test_selected_threshold_result["recall"], 6),
        "test_f1": round(test_selected_threshold_result["f1_score"], 6),
        "test_true_negatives": test_selected_threshold_result["true_negatives"],
        "test_false_positives": test_selected_threshold_result["false_positives"],
        "test_false_negatives": test_selected_threshold_result["false_negatives"],
        "test_true_positives": test_selected_threshold_result["true_positives"],
    }

    return summary_row, method_result


def create_probability_distribution_table(probability_df, probability_columns):
    rows = []

    for probability_col in probability_columns:
        probabilities = probability_df[probability_col]

        rows.append({
            "probability_column": probability_col,
            "minimum": round(float(probabilities.min()), 6),
            "p05": round(float(probabilities.quantile(0.05)), 6),
            "p10": round(float(probabilities.quantile(0.10)), 6),
            "p25": round(float(probabilities.quantile(0.25)), 6),
            "median": round(float(probabilities.quantile(0.50)), 6),
            "p75": round(float(probabilities.quantile(0.75)), 6),
            "p90": round(float(probabilities.quantile(0.90)), 6),
            "p95": round(float(probabilities.quantile(0.95)), 6),
            "maximum": round(float(probabilities.max()), 6),
            "mean": round(float(probabilities.mean()), 6),
        })

    return pd.DataFrame(rows)


def create_risk_band_diagnostic_table(test_prediction_df, probability_col):







    candidate_bands = [
        {
            "banding_version": "candidate_a",
            "low_upper": 0.05,
            "medium_upper": 0.15,
        },
        {
            "banding_version": "candidate_b",
            "low_upper": 0.10,
            "medium_upper": 0.20,
        },
        {
            "banding_version": "candidate_c",
            "low_upper": 0.10,
            "medium_upper": 0.30,
        },
    ]

    rows = []

    for band in candidate_bands:
        low_upper = band["low_upper"]
        medium_upper = band["medium_upper"]

        temp_df = test_prediction_df.copy()

        temp_df["risk_band"] = "high"
        temp_df.loc[temp_df[probability_col] < medium_upper, "risk_band"] = "medium"
        temp_df.loc[temp_df[probability_col] < low_upper, "risk_band"] = "low"

        for risk_band in ["low", "medium", "high"]:
            band_df = temp_df[temp_df["risk_band"] == risk_band]

            if len(band_df) == 0:
                observed_rate = np.nan
            else:
                observed_rate = band_df[TARGET_COL].mean()

            rows.append({
                "banding_version": band["banding_version"],
                "low_upper": low_upper,
                "medium_upper": medium_upper,
                "risk_band": risk_band,
                "count": int(len(band_df)),
                "observed_at_risk_count": int((band_df[TARGET_COL] == 1).sum()),
                "observed_at_risk_rate": round(float(observed_rate), 6) if not pd.isna(observed_rate) else np.nan,
            })

    return pd.DataFrame(rows)


def create_summary_text(
    output_folder,
    selected_probability_method,
    calibration_summary_df,
    final_catboost_reference,
):
    best_probability_row = calibration_summary_df.sort_values(
        [
            "validation_brier_score",
            "validation_expected_calibration_error",
            "validation_log_loss",
        ],
        ascending=[True, True, True],
    ).iloc[0]

    best_screening_row = calibration_summary_df.sort_values(
        [
            "validation_recall_65_f1",
            "validation_recall_65_precision",
            "validation_pr_auc",
        ],
        ascending=[False, False, False],
    ).iloc[0]

    lines = []

    lines.append("STEP 13 PROBABILITY CALIBRATION SUMMARY")
    lines.append("")
    lines.append("Purpose:")
    lines.append("This step evaluates whether probability calibration improves the reliability of the final CatBoost probability output.")
    lines.append("")
    lines.append("Methodological note:")
    lines.append("Calibration models were fitted using validation probabilities and validation labels. The test set was used only for evaluation.")
    lines.append("")
    lines.append("Final CatBoost model being calibrated:")
    lines.append(FINAL_CATBOOST_MODEL_NAME)

    lines.append("")
    lines.append("Best probability-quality method on validation:")
    lines.append(f"- Method: {best_probability_row['calibration_method']}")
    lines.append(f"- Validation Brier score: {best_probability_row['validation_brier_score']}")
    lines.append(f"- Validation expected calibration error: {best_probability_row['validation_expected_calibration_error']}")
    lines.append(f"- Validation log loss: {best_probability_row['validation_log_loss']}")

    lines.append("")
    lines.append("Best screening method on validation:")
    lines.append(f"- Method: {best_screening_row['calibration_method']}")
    lines.append(f"- Threshold: {best_screening_row['validation_recall_65_threshold']}")
    lines.append(f"- Precision: {best_screening_row['validation_recall_65_precision']}")
    lines.append(f"- Recall: {best_screening_row['validation_recall_65_recall']}")
    lines.append(f"- F1-score: {best_screening_row['validation_recall_65_f1']}")

    lines.append("")
    lines.append("Current final CatBoost reference test result:")
    lines.append(f"- Threshold: {final_catboost_reference['threshold']}")
    lines.append(f"- Precision: {final_catboost_reference['precision']}")
    lines.append(f"- Recall: {final_catboost_reference['recall']}")
    lines.append(f"- F1-score: {final_catboost_reference['f1_score']}")
    lines.append(f"- ROC-AUC: {final_catboost_reference['roc_auc']}")
    lines.append(f"- PR-AUC: {final_catboost_reference['average_precision_pr_auc']}")

    lines.append("")
    lines.append("Recommendation:")
    lines.append("Use calibration mainly for probability interpretation and app risk-band design. Do not replace the final classifier unless calibrated results clearly improve screening performance without reducing recall unacceptably.")

    summary_path = output_folder / "step13_probability_calibration_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def load_final_catboost_reference(project_root):
    comparison_path = (
        project_root
        / "outputs"
        / "models"
        / "final_test_evaluation_best_catboost"
        / "final_test_comparison_with_previous_catboost.csv"
    )

    if not comparison_path.exists():
        return None

    comparison_df = pd.read_csv(comparison_path)

    selected_df = comparison_df[
        comparison_df["model_version"] == FINAL_CATBOOST_MODEL_NAME
    ].copy()

    if len(selected_df) == 0:
        return None

    return selected_df.iloc[0].to_dict()


def main():
    project_root = get_project_root()

    validation_path = project_root / "data" / "processed" / "shared_splits" / "validation.csv"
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
        / "probability_calibration_final_catboost"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    if not validation_path.exists():
        raise FileNotFoundError(f"Validation file not found: {validation_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Final CatBoost model not found: {model_path}")

    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    model = joblib.load(model_path)

    X_validation, y_validation, validation_pool = prepare_catboost_pool(validation_df)
    X_test, y_test, test_pool = prepare_catboost_pool(test_df)

    validation_raw_probability = model.predict_proba(validation_pool)[:, 1]
    test_raw_probability = model.predict_proba(test_pool)[:, 1]

    calibration_models = fit_calibration_models(
        validation_raw_probability=validation_raw_probability,
        y_validation=y_validation,
    )

    calibration_methods = [
        "uncalibrated",
        "sigmoid",
        "isotonic",
    ]

    calibration_summary_rows = []
    calibration_results = {}

    validation_prediction_df = pd.DataFrame({
        "y_true": y_validation,
        "raw_probability": validation_raw_probability,
    })

    test_prediction_df = pd.DataFrame({
        "y_true": y_test,
        "raw_probability": test_raw_probability,
    })

    for method_name in calibration_methods:
        validation_calibrated_probability = apply_calibration(
            method_name=method_name,
            raw_probability=validation_raw_probability,
            calibration_models=calibration_models,
        )

        test_calibrated_probability = apply_calibration(
            method_name=method_name,
            raw_probability=test_raw_probability,
            calibration_models=calibration_models,
        )

        validation_prediction_df[f"{method_name}_probability"] = validation_calibrated_probability
        test_prediction_df[f"{method_name}_probability"] = test_calibrated_probability

        summary_row, method_result = evaluate_calibration_method(
            method_name=method_name,
            y_validation=y_validation,
            validation_probability=validation_calibrated_probability,
            y_test=y_test,
            test_probability=test_calibrated_probability,
            output_folder=output_folder,
        )

        calibration_summary_rows.append(summary_row)
        calibration_results[method_name] = method_result

    calibration_summary_df = pd.DataFrame(calibration_summary_rows)

    calibration_summary_df = calibration_summary_df.sort_values(
        [
            "validation_brier_score",
            "validation_expected_calibration_error",
            "validation_log_loss",
        ],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    calibration_summary_df.to_csv(
        output_folder / "calibration_summary.csv",
        index=False,
    )

    validation_prediction_df.to_csv(
        output_folder / "validation_calibrated_probabilities.csv",
        index=False,
    )

    test_prediction_df.to_csv(
        output_folder / "test_calibrated_probabilities.csv",
        index=False,
    )

    probability_distribution_df = create_probability_distribution_table(
        probability_df=test_prediction_df,
        probability_columns=[
            "uncalibrated_probability",
            "sigmoid_probability",
            "isotonic_probability",
        ],
    )

    probability_distribution_df.to_csv(
        output_folder / "test_probability_distribution_summary.csv",
        index=False,
    )

    best_probability_method = calibration_summary_df.iloc[0]["calibration_method"]
    best_probability_col = f"{best_probability_method}_probability"

    risk_band_diagnostic_df = create_risk_band_diagnostic_table(
        test_prediction_df=pd.concat(
            [
                test_df.reset_index(drop=True),
                test_prediction_df[[best_probability_col]].reset_index(drop=True),
            ],
            axis=1,
        ),
        probability_col=best_probability_col,
    )

    risk_band_diagnostic_df.to_csv(
        output_folder / "risk_band_candidate_diagnostics.csv",
        index=False,
    )

    final_catboost_reference = load_final_catboost_reference(project_root)

    if final_catboost_reference is None:
        final_catboost_reference = {
            "threshold": CURRENT_FINAL_THRESHOLD,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "roc_auc": None,
            "average_precision_pr_auc": None,
        }

    final_results = {
        "model_name": FINAL_CATBOOST_MODEL_NAME,
        "model_path": str(model_path),
        "calibration_methods": calibration_methods,
        "calibration_summary": calibration_summary_df.to_dict(orient="records"),
        "calibration_results": calibration_results,
        "best_probability_quality_method_by_validation": best_probability_method,
        "final_catboost_reference": final_catboost_reference,
    }

    save_json(
        final_results,
        output_folder / "probability_calibration_results.json",
    )

    summary_path = create_summary_text(
        output_folder=output_folder,
        selected_probability_method=best_probability_method,
        calibration_summary_df=calibration_summary_df,
        final_catboost_reference=final_catboost_reference,
    )

    print("\nSTEP 13 COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\nCalibration summary sorted by validation probability quality:")
    print(calibration_summary_df.to_string(index=False))

    print("\nTest probability distribution summary:")
    print(probability_distribution_df.to_string(index=False))

    print("\nRisk band candidate diagnostics using best probability-quality method:")
    print(risk_band_diagnostic_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Review calibration results. Then decide whether to use calibrated probabilities only for risk bands or keep raw probabilities.")


if __name__ == "__main__":
    main()