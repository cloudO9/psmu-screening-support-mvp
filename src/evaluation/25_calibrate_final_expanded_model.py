from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold


warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_ARTIFACT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_selected_model_artifacts"
FINAL_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "final_selected_model"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_calibration"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "final_calibration"
NOTES_DIR = PROJECT_ROOT / "outputs" / "notes"
EVIDENCE_PACK = PROJECT_ROOT / "outputs" / "final_ml_evidence_pack"

VAL_PRED_PATH = FINAL_ARTIFACT_DIR / "02_validation_predictions_with_final_thresholds.csv"
TEST_PRED_PATH = FINAL_ARTIFACT_DIR / "03_test_predictions_with_final_thresholds.csv"

TARGET_COL = "target_at_risk"
RAW_PROB_COL = "model_probability"
MODEL_LABEL = "final_tuned_catboost_run22"
CV_SPLITS = 5
CV_REPEATS = 20
CV_RANDOM_STATE = 42
PRIMARY_SELECTION_METRIC = "mean_log_loss"
RISK_BANDS = {
    "low": "p < 0.05",
    "watchlist": "0.05 <= p < 0.10",
    "elevated": "0.10 <= p < 0.20",
    "high": "p >= 0.20",
}


def clip_probs(prob):
    return np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []

    for index in range(n_bins):
        lower = bins[index]
        upper = bins[index + 1]
        if index == n_bins - 1:
            mask = (y_prob >= lower) & (y_prob <= upper)
        else:
            mask = (y_prob >= lower) & (y_prob < upper)

        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": index + 1,
                    "lower": lower,
                    "upper": upper,
                    "count": 0,
                    "mean_predicted_probability": np.nan,
                    "observed_positive_rate": np.nan,
                    "absolute_gap": np.nan,
                    "weighted_gap": 0.0,
                }
            )
            continue

        mean_prob = float(y_prob[mask].mean())
        observed_rate = float(y_true[mask].mean())
        gap = abs(mean_prob - observed_rate)
        weighted_gap = gap * count / len(y_true)
        ece += weighted_gap
        rows.append(
            {
                "bin": index + 1,
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_predicted_probability": mean_prob,
                "observed_positive_rate": observed_rate,
                "absolute_gap": gap,
                "weighted_gap": weighted_gap,
            }
        )

    return float(ece), pd.DataFrame(rows)


def evaluate_probabilities(y_true, y_prob, split_name, calibration_method, evaluation_role):
    probabilities = clip_probs(y_prob)
    ece, bins = expected_calibration_error(y_true, probabilities)
    metrics = {
        "model_label": MODEL_LABEL,
        "split": split_name,
        "evaluation_role": evaluation_role,
        "calibration_method": calibration_method,
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities)),
        "ece_10_bins": float(ece),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "mean_probability": float(np.mean(probabilities)),
        "min_probability": float(np.min(probabilities)),
        "max_probability": float(np.max(probabilities)),
        "actual_positive_rate": float(np.mean(y_true)),
    }
    bins["split"] = split_name
    bins["evaluation_role"] = evaluation_role
    bins["calibration_method"] = calibration_method
    bins["model_label"] = MODEL_LABEL
    return metrics, bins


def fit_sigmoid(probabilities, labels):
    model = LogisticRegression(solver="lbfgs", random_state=CV_RANDOM_STATE)
    model.fit(np.asarray(probabilities).reshape(-1, 1), labels)
    return model


def fit_isotonic(probabilities, labels):
    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(probabilities, labels)
    return model


def predict_method(method, model, probabilities):
    if method == "sigmoid":
        return model.predict_proba(np.asarray(probabilities).reshape(-1, 1))[:, 1]
    if method == "isotonic":
        return model.predict(probabilities)
    if method == "uncalibrated":
        return np.asarray(probabilities, dtype=float)
    raise ValueError(f"Unsupported calibration method: {method}")


def validation_only_method_selection(raw_probabilities, labels):
    splitter = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS,
        n_repeats=CV_REPEATS,
        random_state=CV_RANDOM_STATE,
    )
    fold_rows = []
    prediction_sums = {
        "sigmoid": np.zeros(len(labels), dtype=float),
        "isotonic": np.zeros(len(labels), dtype=float),
    }
    prediction_counts = np.zeros(len(labels), dtype=int)

    for fold_index, (train_indices, validation_indices) in enumerate(
        splitter.split(np.asarray(raw_probabilities).reshape(-1, 1), labels), start=1
    ):
        train_prob = raw_probabilities[train_indices]
        train_labels = labels[train_indices]
        fold_prob = raw_probabilities[validation_indices]
        fold_labels = labels[validation_indices]

        models = {
            "sigmoid": fit_sigmoid(train_prob, train_labels),
            "isotonic": fit_isotonic(train_prob, train_labels),
        }

        method_predictions = {"uncalibrated": fold_prob}
        for method, model in models.items():
            method_predictions[method] = predict_method(method, model, fold_prob)
            prediction_sums[method][validation_indices] += method_predictions[method]
        prediction_counts[validation_indices] += 1

        for method, predictions in method_predictions.items():
            metrics, _ = evaluate_probabilities(
                fold_labels,
                predictions,
                split_name="validation_cv_fold",
                calibration_method=method,
                evaluation_role="method_selection_validation_only",
            )
            metrics["fold"] = fold_index
            fold_rows.append(metrics)

    fold_metrics = pd.DataFrame(fold_rows)
    summary = (
        fold_metrics.groupby("calibration_method", as_index=False)
        .agg(
            mean_brier_score=("brier_score", "mean"),
            std_brier_score=("brier_score", "std"),
            mean_log_loss=("log_loss", "mean"),
            std_log_loss=("log_loss", "std"),
            mean_ece_10_bins=("ece_10_bins", "mean"),
            std_ece_10_bins=("ece_10_bins", "std"),
        )
    )

    calibrated_candidates = summary[summary["calibration_method"].isin(["sigmoid", "isotonic"])]
    selected_method = calibrated_candidates.sort_values(
        [PRIMARY_SELECTION_METRIC, "mean_brier_score", "mean_ece_10_bins", "calibration_method"]
    ).iloc[0]["calibration_method"]
    summary["selected"] = summary["calibration_method"].eq(selected_method)
    summary["selection_data"] = "validation_only_repeated_stratified_cv"
    summary["primary_selection_metric"] = PRIMARY_SELECTION_METRIC

    averaged_oof = {"uncalibrated": np.asarray(raw_probabilities, dtype=float)}
    for method in ["sigmoid", "isotonic"]:
        averaged_oof[method] = prediction_sums[method] / prediction_counts

    return selected_method, fold_metrics, summary, averaged_oof


def assign_risk_band(probability):
    if probability < 0.05:
        return "low"
    if probability < 0.10:
        return "watchlist"
    if probability < 0.20:
        return "elevated"
    return "high"


def build_risk_band_table(dataframe, split_name, probability_column):
    temp = dataframe.copy()
    temp["risk_band"] = temp[probability_column].apply(assign_risk_band)
    rows = []
    for band in ["low", "watchlist", "elevated", "high"]:
        group = temp[temp["risk_band"] == band]
        rows.append(
            {
                "split": split_name,
                "risk_band": band,
                "count": int(len(group)),
                "actual_positive_count": int(group[TARGET_COL].sum()) if len(group) else 0,
                "observed_positive_rate": float(group[TARGET_COL].mean()) if len(group) else np.nan,
                "mean_sigmoid_probability": float(group[probability_column].mean()) if len(group) else np.nan,
                "min_sigmoid_probability": float(group[probability_column].min()) if len(group) else np.nan,
                "max_sigmoid_probability": float(group[probability_column].max()) if len(group) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def create_reliability_plot(bin_dataframe, output_path):
    try:
        import matplotlib.pyplot as plt

        plot_data = bin_dataframe[bin_dataframe["count"] > 0]
        plt.figure(figsize=(6, 6))
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.scatter(
            plot_data["mean_predicted_probability"],
            plot_data["observed_positive_rate"],
        )
        plt.xlabel("Mean predicted probability")
        plt.ylabel("Observed positive rate")
        plt.title("Reliability diagram: selected sigmoid calibration, final test")
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()
    except Exception as exc:
        print(f"Could not create reliability plot: {exc}")


def write_active_documentation(config, selection_summary, final_metrics):
    sigmoid_row = selection_summary[selection_summary["calibration_method"] == "sigmoid"].iloc[0]
    isotonic_row = selection_summary[selection_summary["calibration_method"] == "isotonic"].iloc[0]
    test_row = final_metrics[
        (final_metrics["split"] == "test")
        & (final_metrics["calibration_method"] == "sigmoid")
    ].iloc[0]

    note = f"""# Final Calibration Decision

## Corrected method selection

Sigmoid calibration is retained for the final calibrated probability display. The method was reselected without using final-test performance.

The saved validation predictions were evaluated with repeated stratified {CV_SPLITS}-fold cross-validation repeated {CV_REPEATS} times. Calibration models were fitted only on each validation-training fold and assessed on the held-out validation fold. Mean fold log loss was the primary selection metric because it penalises overconfident probability errors.

Validation-only selection results:

- Sigmoid mean log loss: {sigmoid_row['mean_log_loss']:.6f}
- Sigmoid mean Brier score: {sigmoid_row['mean_brier_score']:.6f}
- Sigmoid mean ECE: {sigmoid_row['mean_ece_10_bins']:.6f}
- Isotonic mean log loss: {isotonic_row['mean_log_loss']:.6f}
- Isotonic mean Brier score: {isotonic_row['mean_brier_score']:.6f}
- Isotonic mean ECE: {isotonic_row['mean_ece_10_bins']:.6f}

Sigmoid had the lower mean validation-fold log loss. After selection, the sigmoid calibrator was fitted once on the full validation split. The final test set was then used only to evaluate the selected method.

Final selected-method test evaluation:

- Sigmoid Brier score: {test_row['brier_score']:.6f}
- Sigmoid log loss: {test_row['log_loss']:.6f}
- Sigmoid ECE: {test_row['ece_10_bins']:.6f}

## Screening and risk display

The binary screening decision still uses the raw CatBoost probability threshold of 0.30. Calibration does not change the binary threshold.

The calibrated probability is used for these descriptive display bands:

- Low: p < 0.05
- Watchlist: 0.05 <= p < 0.10
- Elevated: 0.10 <= p < 0.20
- High: p >= 0.20

These bands are communication categories, not clinical thresholds. They existed before this correction, and earlier exploratory work reviewed test-set band diagnostics. The current correction therefore does not claim that the band boundaries are fully independent or clinically validated. They are retained for continuity and do not determine the raw screening flag.
"""
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    (NOTES_DIR / "final_calibration_decision.md").write_text(note, encoding="utf-8")

    evidence_note = EVIDENCE_PACK / "05_notes" / "final_calibration_decision.md"
    evidence_note.parent.mkdir(parents=True, exist_ok=True)
    evidence_note.write_text(note, encoding="utf-8")

    config_path = FINAL_MODEL_DIR / "final_calibration_config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    evidence_config = EVIDENCE_PACK / "01_model_artifacts" / "final_calibration_config.json"
    evidence_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main():
    for path, label in [(VAL_PRED_PATH, "validation"), (TEST_PRED_PATH, "test")]:
        if not path.exists():
            raise FileNotFoundError(f"Required {label} prediction evidence is missing.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    validation_df = pd.read_csv(VAL_PRED_PATH)
    test_df = pd.read_csv(TEST_PRED_PATH)
    validation_labels = validation_df[TARGET_COL].astype(int).to_numpy()
    test_labels = test_df[TARGET_COL].astype(int).to_numpy()
    validation_raw = validation_df[RAW_PROB_COL].astype(float).to_numpy()
    test_raw = test_df[RAW_PROB_COL].astype(float).to_numpy()

    selected_method, fold_metrics, selection_summary, averaged_oof = validation_only_method_selection(
        validation_raw, validation_labels
    )
    if selected_method != "sigmoid":
        raise RuntimeError(
            f"Validation-only calibration selection chose {selected_method}; the backend sigmoid implementation must not be updated automatically."
        )

    sigmoid_model = fit_sigmoid(validation_raw, validation_labels)
    isotonic_model = fit_isotonic(validation_raw, validation_labels)
    validation_sigmoid = predict_method("sigmoid", sigmoid_model, validation_raw)
    validation_isotonic = predict_method("isotonic", isotonic_model, validation_raw)
    test_sigmoid = predict_method("sigmoid", sigmoid_model, test_raw)

    metric_rows = []
    bin_tables = []
    for method, probabilities in averaged_oof.items():
        metrics, bins = evaluate_probabilities(
            validation_labels,
            probabilities,
            split_name="validation",
            calibration_method=method,
            evaluation_role="out_of_fold_method_selection",
        )
        metric_rows.append(metrics)
        bin_tables.append(bins)

    for method, probabilities in [("uncalibrated", test_raw), ("sigmoid", test_sigmoid)]:
        metrics, bins = evaluate_probabilities(
            test_labels,
            probabilities,
            split_name="test",
            calibration_method=method,
            evaluation_role="final_evaluation_after_selection",
        )
        metric_rows.append(metrics)
        bin_tables.append(bins)

    metrics_df = pd.DataFrame(metric_rows)
    bins_df = pd.concat(bin_tables, ignore_index=True)
    selection_summary.to_csv(OUTPUT_DIR / "00_validation_cv_method_selection.csv", index=False)
    fold_metrics.to_csv(OUTPUT_DIR / "00b_validation_cv_fold_metrics.csv", index=False)
    metrics_df.to_csv(OUTPUT_DIR / "01_calibration_metrics.csv", index=False)
    bins_df.to_csv(OUTPUT_DIR / "02_reliability_bins.csv", index=False)

    validation_output = validation_df.copy()
    validation_output["prob_uncalibrated"] = validation_raw
    validation_output["prob_sigmoid"] = validation_sigmoid
    validation_output["prob_isotonic"] = validation_isotonic
    validation_output["final_calibrated_probability"] = validation_sigmoid
    validation_output["final_risk_band"] = validation_output["final_calibrated_probability"].apply(assign_risk_band)

    test_output = test_df.copy()
    test_output["prob_uncalibrated"] = test_raw
    test_output["prob_sigmoid"] = test_sigmoid
    test_output["final_calibrated_probability"] = test_sigmoid
    test_output["final_risk_band"] = test_output["final_calibrated_probability"].apply(assign_risk_band)

    validation_output.to_csv(OUTPUT_DIR / "03_validation_predictions_calibrated.csv", index=False)
    test_output.to_csv(OUTPUT_DIR / "04_test_predictions_calibrated.csv", index=False)
    validation_output.to_csv(FINAL_ARTIFACT_DIR / "04_validation_predictions_final_calibrated_sigmoid.csv", index=False)
    test_output.to_csv(FINAL_ARTIFACT_DIR / "05_test_predictions_final_calibrated_sigmoid.csv", index=False)

    risk_summary = pd.concat(
        [
            build_risk_band_table(validation_output, "validation", "final_calibrated_probability"),
            build_risk_band_table(test_output, "test", "final_calibrated_probability"),
        ],
        ignore_index=True,
    )
    risk_summary.to_csv(OUTPUT_DIR / "05_final_sigmoid_risk_band_summary.csv", index=False)
    risk_summary.to_csv(FINAL_ARTIFACT_DIR / "06_final_sigmoid_risk_band_summary.csv", index=False)

    method_comparison = selection_summary.copy()
    method_comparison.to_csv(FINAL_ARTIFACT_DIR / "07_final_calibration_method_comparison.csv", index=False)

    calibrator = {
        "calibration_method": "sigmoid",
        "calibration_method_selection_data": "validation_only_repeated_stratified_cross_validation",
        "calibration_method_selection_folds": CV_SPLITS,
        "calibration_method_selection_repeats": CV_REPEATS,
        "primary_selection_metric": PRIMARY_SELECTION_METRIC,
        "calibration_training_split": "full_validation_after_method_selection",
        "final_test_role": "evaluation_only_after_method_selection",
        "input_probability": "raw_catboost_probability",
        "formula": "1 / (1 + exp(-(intercept + coefficient * raw_probability)))",
        "intercept": float(sigmoid_model.intercept_[0]),
        "coefficient": float(sigmoid_model.coef_[0, 0]),
        "positive_class_index": 1,
    }
    calibrator_path = FINAL_MODEL_DIR / "final_sigmoid_calibrator.json"
    calibrator_path.write_text(json.dumps(calibrator, indent=2) + "\n", encoding="utf-8")
    evidence_calibrator = EVIDENCE_PACK / "01_model_artifacts" / "final_sigmoid_calibrator.json"
    evidence_calibrator.write_text(json.dumps(calibrator, indent=2) + "\n", encoding="utf-8")

    config = {
        "final_calibration_method": "sigmoid",
        "method_selection_data": "validation_only_repeated_stratified_cross_validation",
        "method_selection_folds": CV_SPLITS,
        "method_selection_repeats": CV_REPEATS,
        "primary_selection_metric": PRIMARY_SELECTION_METRIC,
        "calibrator_fit_data": "full_validation_split_after_method_selection",
        "final_test_role": "evaluation_only_after_method_selection",
        "binary_screening_threshold": 0.30,
        "balanced_comparison_threshold": 0.42,
        "risk_band_probability_source": "prob_sigmoid",
        "risk_bands": RISK_BANDS,
        "risk_band_status": "descriptive communication categories, not clinical thresholds",
        "risk_band_limitation": (
            "The cutoffs predated this correction and earlier exploratory evidence reviewed test-set band diagnostics. "
            "They are retained for continuity and are not claimed to be independently selected or clinically validated."
        ),
        "important_note": (
            "The binary screening decision uses the raw model probability threshold. "
            "The sigmoid calibrated probability is used only for probability display and descriptive risk bands."
        ),
    }

    write_active_documentation(config, selection_summary, metrics_df)

    evidence_metrics = EVIDENCE_PACK / "02_key_tables" / "01_calibration_metrics.csv"
    metrics_df.to_csv(evidence_metrics, index=False)
    selection_evidence = EVIDENCE_PACK / "02_key_tables" / "00_validation_cv_calibration_selection.csv"
    selection_summary.to_csv(selection_evidence, index=False)
    evidence_risk = EVIDENCE_PACK / "02_key_tables" / "06_final_sigmoid_risk_band_summary.csv"
    risk_summary.to_csv(evidence_risk, index=False)

    final_test_bins = bins_df[
        (bins_df["split"] == "test") & (bins_df["calibration_method"] == "sigmoid")
    ]
    create_reliability_plot(final_test_bins, FIGURE_DIR / "02_reliability_sigmoid_test.png")

    summary_lines = [
        "Final sigmoid calibration artefacts regenerated with validation-only method selection.",
        f"Selected method: {selected_method}",
        f"Selection design: repeated stratified {CV_SPLITS}-fold CV, {CV_REPEATS} repeats, validation predictions only",
        f"Primary selection metric: {PRIMARY_SELECTION_METRIC}",
        "Final test role: evaluation only after selection",
        "",
        "Validation-only method-selection summary:",
        selection_summary.to_string(index=False),
        "",
        "Active calibration metrics:",
        metrics_df.to_string(index=False),
        "",
        "Risk-band limitation: retained descriptive bands are not claimed as independently selected or clinically validated.",
    ]
    summary_text = "\n".join(summary_lines)
    (OUTPUT_DIR / "06_calibration_summary.txt").write_text(summary_text, encoding="utf-8")
    (FINAL_ARTIFACT_DIR / "08_final_sigmoid_calibration_summary.txt").write_text(summary_text, encoding="utf-8")

    print(summary_text)


if __name__ == "__main__":
    main()
