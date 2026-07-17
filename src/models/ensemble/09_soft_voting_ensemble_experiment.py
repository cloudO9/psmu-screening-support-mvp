from pathlib import Path
import json
import pandas as pd
import numpy as np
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


MODEL_PATHS = {
    "catboost": [
        "outputs",
        "models",
        "catboost_balancing_experiments",
        "undersample_not_at_risk_3_to_1_ratio_class_weight",
        "model.joblib",
    ],
    "xgboost": [
        "outputs",
        "models",
        "xgboost_experiments",
        "xgboost_undersample_5_to_1_no_weight",
        "model_pipeline.joblib",
    ],
    "random_forest": [
        "outputs",
        "models",
        "random_forest_experiments",
        "random_forest_undersample_3_to_1_ratio_weight",
        "model_pipeline.joblib",
    ],
}


def get_project_root():









    return Path(__file__).resolve().parents[3]


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def get_model_path(project_root, model_name):
    return project_root.joinpath(*MODEL_PATHS[model_name])


def prepare_feature_dataframe(df):
    X = df[FEATURES].copy()
    X["Gender"] = X["Gender"].astype(str)
    return X


def prepare_catboost_pool(df):
    X = prepare_feature_dataframe(df)
    y = df[TARGET_COL].astype(int).copy()

    pool = Pool(
        data=X,
        label=y,
        cat_features=CATEGORICAL_FEATURES,
    )

    return X, y, pool


def load_models(project_root):
    catboost_path = get_model_path(project_root, "catboost")
    xgboost_path = get_model_path(project_root, "xgboost")
    random_forest_path = get_model_path(project_root, "random_forest")

    if not catboost_path.exists():
        raise FileNotFoundError(f"CatBoost model not found: {catboost_path}")

    if not xgboost_path.exists():
        raise FileNotFoundError(f"XGBoost model not found: {xgboost_path}")

    if not random_forest_path.exists():
        raise FileNotFoundError(f"Random Forest model not found: {random_forest_path}")

    models = {
        "catboost": joblib.load(catboost_path),
        "xgboost": joblib.load(xgboost_path),
        "random_forest": joblib.load(random_forest_path),
    }

    model_paths = {
        "catboost": str(catboost_path),
        "xgboost": str(xgboost_path),
        "random_forest": str(random_forest_path),
    }

    return models, model_paths


def predict_base_model_probabilities(models, df):
    X = prepare_feature_dataframe(df)

    _, y, catboost_pool = prepare_catboost_pool(df)

    catboost_probabilities = models["catboost"].predict_proba(catboost_pool)[:, 1]
    xgboost_probabilities = models["xgboost"].predict_proba(X)[:, 1]
    random_forest_probabilities = models["random_forest"].predict_proba(X)[:, 1]

    probability_df = pd.DataFrame({
        "y_true": y,
        "catboost_probability": catboost_probabilities,
        "xgboost_probability": xgboost_probabilities,
        "random_forest_probability": random_forest_probabilities,
    })

    return probability_df


def evaluate_probability_scores(y_true, y_probability):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
    }


def create_ensemble_probabilities(probability_df, validation_model_scores=None):
    ensemble_df = probability_df.copy()

    ensemble_df["equal_soft_voting_probability"] = (
        ensemble_df["catboost_probability"]
        + ensemble_df["xgboost_probability"]
        + ensemble_df["random_forest_probability"]
    ) / 3

    ensemble_df["catboost_weighted_soft_voting_probability"] = (
        0.50 * ensemble_df["catboost_probability"]
        + 0.25 * ensemble_df["xgboost_probability"]
        + 0.25 * ensemble_df["random_forest_probability"]
    )

    if validation_model_scores is None:
        pr_auc_weights = {
            "catboost": 1 / 3,
            "xgboost": 1 / 3,
            "random_forest": 1 / 3,
        }
    else:
        total_pr_auc = (
            validation_model_scores["catboost"]["pr_auc"]
            + validation_model_scores["xgboost"]["pr_auc"]
            + validation_model_scores["random_forest"]["pr_auc"]
        )

        pr_auc_weights = {
            "catboost": validation_model_scores["catboost"]["pr_auc"] / total_pr_auc,
            "xgboost": validation_model_scores["xgboost"]["pr_auc"] / total_pr_auc,
            "random_forest": validation_model_scores["random_forest"]["pr_auc"] / total_pr_auc,
        }

    ensemble_df["pr_auc_weighted_soft_voting_probability"] = (
        pr_auc_weights["catboost"] * ensemble_df["catboost_probability"]
        + pr_auc_weights["xgboost"] * ensemble_df["xgboost_probability"]
        + pr_auc_weights["random_forest"] * ensemble_df["random_forest_probability"]
    )

    return ensemble_df, pr_auc_weights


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
    threshold_values = np.round(np.arange(0.05, 0.951, 0.01), 2)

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


def evaluate_validation_ensemble_methods(validation_ensemble_df, output_folder):
    y_val = validation_ensemble_df["y_true"].astype(int)

    ensemble_methods = {
        "equal_soft_voting": "equal_soft_voting_probability",
        "catboost_weighted_soft_voting": "catboost_weighted_soft_voting_probability",
        "pr_auc_weighted_soft_voting": "pr_auc_weighted_soft_voting_probability",
    }

    summary_rows = []

    for method_name, probability_col in ensemble_methods.items():
        y_probability = validation_ensemble_df[probability_col]

        roc_auc = roc_auc_score(y_val, y_probability)
        pr_auc = average_precision_score(y_val, y_probability)

        (
            threshold_df,
            best_f1_row,
            best_recall_70_row,
            best_recall_65_row,
            best_recall_60_row,
        ) = find_best_thresholds(
            y_true=y_val,
            y_probability=y_probability,
        )

        method_folder = output_folder / method_name
        method_folder.mkdir(parents=True, exist_ok=True)

        threshold_df.to_csv(
            method_folder / "validation_threshold_search.csv",
            index=False,
        )

        result = {
            "ensemble_method": method_name,
            "probability_column": probability_col,
            "validation_roc_auc": float(roc_auc),
            "validation_pr_auc": float(pr_auc),
            "best_f1_threshold": best_f1_row,
            "best_precision_with_recall_at_least_0_70": best_recall_70_row,
            "best_precision_with_recall_at_least_0_65": best_recall_65_row,
            "best_precision_with_recall_at_least_0_60": best_recall_60_row,
        }

        save_json(
            result,
            method_folder / "validation_ensemble_result.json",
        )

        summary_rows.append({
            "ensemble_method": method_name,
            "probability_column": probability_col,
            "validation_roc_auc": round(roc_auc, 6),
            "validation_pr_auc": round(pr_auc, 6),

            "best_f1_threshold": round(best_f1_row["threshold"], 2),
            "best_f1_precision": round(best_f1_row["precision"], 6),
            "best_f1_recall": round(best_f1_row["recall"], 6),
            "best_f1_score": round(best_f1_row["f1_score"], 6),

            "recall_70_rule_threshold": round(best_recall_70_row["threshold"], 2),
            "recall_70_rule_precision": round(best_recall_70_row["precision"], 6),
            "recall_70_rule_recall": round(best_recall_70_row["recall"], 6),
            "recall_70_rule_f1": round(best_recall_70_row["f1_score"], 6),

            "recall_65_rule_threshold": round(best_recall_65_row["threshold"], 2),
            "recall_65_rule_precision": round(best_recall_65_row["precision"], 6),
            "recall_65_rule_recall": round(best_recall_65_row["recall"], 6),
            "recall_65_rule_f1": round(best_recall_65_row["f1_score"], 6),

            "recall_60_rule_threshold": round(best_recall_60_row["threshold"], 2),
            "recall_60_rule_precision": round(best_recall_60_row["precision"], 6),
            "recall_60_rule_recall": round(best_recall_60_row["recall"], 6),
            "recall_60_rule_f1": round(best_recall_60_row["f1_score"], 6),
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        [
            "recall_65_rule_f1",
            "recall_65_rule_precision",
            "validation_pr_auc",
            "validation_roc_auc",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    summary_df.to_csv(
        output_folder / "ensemble_validation_summary.csv",
        index=False,
    )

    selected_ensemble = summary_df.iloc[0].to_dict()

    return summary_df, selected_ensemble


def evaluate_selected_ensemble_on_test(test_ensemble_df, selected_ensemble):
    y_test = test_ensemble_df["y_true"].astype(int)
    probability_col = selected_ensemble["probability_column"]
    threshold = float(selected_ensemble["recall_65_rule_threshold"])

    y_probability = test_ensemble_df[probability_col]

    roc_auc = roc_auc_score(y_test, y_probability)
    pr_auc = average_precision_score(y_test, y_probability)

    selected_test_result = evaluate_at_threshold(
        y_true=y_test,
        y_probability=y_probability,
        threshold=threshold,
    )

    selected_test_result["roc_auc"] = float(roc_auc)
    selected_test_result["average_precision_pr_auc"] = float(pr_auc)

    return selected_test_result


def create_test_prediction_table(test_df, test_ensemble_df, selected_ensemble):
    probability_col = selected_ensemble["probability_column"]
    threshold = float(selected_ensemble["recall_65_rule_threshold"])

    prediction_df = test_df.copy()

    prediction_df["catboost_probability"] = test_ensemble_df["catboost_probability"]
    prediction_df["xgboost_probability"] = test_ensemble_df["xgboost_probability"]
    prediction_df["random_forest_probability"] = test_ensemble_df["random_forest_probability"]
    prediction_df["ensemble_probability"] = test_ensemble_df[probability_col]
    prediction_df["selected_ensemble_method"] = selected_ensemble["ensemble_method"]
    prediction_df["selected_threshold"] = threshold
    prediction_df["predicted_at_risk"] = (
        prediction_df["ensemble_probability"] >= threshold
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


def load_step8_catboost_test_result(project_root):
    path = (
        project_root
        / "outputs"
        / "models"
        / "final_test_evaluation_best_catboost"
        / "final_test_comparison_with_previous_catboost.csv"
    )

    if not path.exists():
        return None

    df = pd.read_csv(path)

    selected_catboost_df = df[
        df["model_version"] == "catboost_undersample_not_at_risk_3_to_1_ratio_class_weight"
    ].copy()

    if len(selected_catboost_df) == 0:
        return None

    return selected_catboost_df.iloc[0].to_dict()


def create_final_comparison_table(project_root, selected_ensemble, ensemble_test_result):
    rows = []

    catboost_result = load_step8_catboost_test_result(project_root)

    if catboost_result is not None:
        rows.append({
            "model_version": "best_catboost_from_step8",
            "threshold": catboost_result["threshold"],
            "accuracy": catboost_result["accuracy"],
            "precision": catboost_result["precision"],
            "recall": catboost_result["recall"],
            "f1_score": catboost_result["f1_score"],
            "roc_auc": catboost_result["roc_auc"],
            "average_precision_pr_auc": catboost_result["average_precision_pr_auc"],
            "true_negatives": int(catboost_result["true_negatives"]),
            "false_positives": int(catboost_result["false_positives"]),
            "false_negatives": int(catboost_result["false_negatives"]),
            "true_positives": int(catboost_result["true_positives"]),
        })

    rows.append({
        "model_version": f"selected_ensemble_{selected_ensemble['ensemble_method']}",
        "threshold": ensemble_test_result["threshold"],
        "accuracy": ensemble_test_result["accuracy"],
        "precision": ensemble_test_result["precision"],
        "recall": ensemble_test_result["recall"],
        "f1_score": ensemble_test_result["f1_score"],
        "roc_auc": ensemble_test_result["roc_auc"],
        "average_precision_pr_auc": ensemble_test_result["average_precision_pr_auc"],
        "true_negatives": ensemble_test_result["true_negatives"],
        "false_positives": ensemble_test_result["false_positives"],
        "false_negatives": ensemble_test_result["false_negatives"],
        "true_positives": ensemble_test_result["true_positives"],
    })

    comparison_df = pd.DataFrame(rows)

    return comparison_df


def create_summary_text(
    output_folder,
    model_paths,
    validation_model_scores,
    pr_auc_weights,
    ensemble_validation_summary_df,
    selected_ensemble,
    ensemble_test_result,
    final_comparison_df,
):
    lines = []

    lines.append("STEP 9 SOFT-VOTING ENSEMBLE SUMMARY")
    lines.append("")
    lines.append("Purpose:")
    lines.append("This experiment tests whether combining CatBoost, XGBoost, and Random Forest probabilities improves screening performance.")
    lines.append("")
    lines.append("Base models loaded:")
    for model_name, model_path in model_paths.items():
        lines.append(f"- {model_name}: {model_path}")

    lines.append("")
    lines.append("Validation PR-AUC weights used for pr_auc_weighted_soft_voting:")
    for model_name, weight in pr_auc_weights.items():
        lines.append(f"- {model_name}: {round(weight, 6)}")

    lines.append("")
    lines.append("Base model validation probability scores:")
    for model_name, scores in validation_model_scores.items():
        lines.append(
            f"- {model_name}: ROC-AUC={round(scores['roc_auc'], 6)}, PR-AUC={round(scores['pr_auc'], 6)}"
        )

    lines.append("")
    lines.append("Selected ensemble method based on validation:")
    lines.append(f"- Method: {selected_ensemble['ensemble_method']}")
    lines.append(f"- Validation threshold: {selected_ensemble['recall_65_rule_threshold']}")
    lines.append(f"- Validation precision: {selected_ensemble['recall_65_rule_precision']}")
    lines.append(f"- Validation recall: {selected_ensemble['recall_65_rule_recall']}")
    lines.append(f"- Validation F1-score: {selected_ensemble['recall_65_rule_f1']}")
    lines.append(f"- Validation ROC-AUC: {selected_ensemble['validation_roc_auc']}")
    lines.append(f"- Validation PR-AUC: {selected_ensemble['validation_pr_auc']}")

    lines.append("")
    lines.append("Selected ensemble test result:")
    lines.append(f"- Threshold: {ensemble_test_result['threshold']}")
    lines.append(f"- Accuracy: {ensemble_test_result['accuracy']}")
    lines.append(f"- Precision: {ensemble_test_result['precision']}")
    lines.append(f"- Recall: {ensemble_test_result['recall']}")
    lines.append(f"- F1-score: {ensemble_test_result['f1_score']}")
    lines.append(f"- ROC-AUC: {ensemble_test_result['roc_auc']}")
    lines.append(f"- PR-AUC: {ensemble_test_result['average_precision_pr_auc']}")
    lines.append(f"- True positives: {ensemble_test_result['true_positives']}")
    lines.append(f"- False positives: {ensemble_test_result['false_positives']}")
    lines.append(f"- False negatives: {ensemble_test_result['false_negatives']}")
    lines.append(f"- True negatives: {ensemble_test_result['true_negatives']}")

    lines.append("")
    lines.append("Final comparison:")
    for _, row in final_comparison_df.iterrows():
        lines.append(
            f"- {row['model_version']}: "
            f"precision={row['precision']}, "
            f"recall={row['recall']}, "
            f"F1={row['f1_score']}, "
            f"ROC-AUC={row['roc_auc']}, "
            f"PR-AUC={row['average_precision_pr_auc']}"
        )

    lines.append("")
    lines.append("Interpretation:")
    lines.append("If the ensemble does not improve the test F1-score or recall-precision balance compared with the best CatBoost model, CatBoost should remain the final model.")

    summary_path = output_folder / "step9_soft_voting_ensemble_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    validation_path = project_root / "data" / "processed" / "shared_splits" / "validation.csv"
    test_path = project_root / "data" / "processed" / "shared_splits" / "test.csv"

    output_folder = (
        project_root
        / "outputs"
        / "models"
        / "soft_voting_ensemble_experiment"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    models, model_paths = load_models(project_root)

    validation_probability_df = predict_base_model_probabilities(
        models=models,
        df=validation_df,
    )

    validation_model_scores = {
        "catboost": evaluate_probability_scores(
            validation_probability_df["y_true"],
            validation_probability_df["catboost_probability"],
        ),
        "xgboost": evaluate_probability_scores(
            validation_probability_df["y_true"],
            validation_probability_df["xgboost_probability"],
        ),
        "random_forest": evaluate_probability_scores(
            validation_probability_df["y_true"],
            validation_probability_df["random_forest_probability"],
        ),
    }

    validation_ensemble_df, pr_auc_weights = create_ensemble_probabilities(
        probability_df=validation_probability_df,
        validation_model_scores=validation_model_scores,
    )

    validation_ensemble_df.to_csv(
        output_folder / "validation_ensemble_probabilities.csv",
        index=False,
    )

    ensemble_validation_summary_df, selected_ensemble = evaluate_validation_ensemble_methods(
        validation_ensemble_df=validation_ensemble_df,
        output_folder=output_folder,
    )

    test_probability_df = predict_base_model_probabilities(
        models=models,
        df=test_df,
    )

    test_ensemble_df, _ = create_ensemble_probabilities(
        probability_df=test_probability_df,
        validation_model_scores=validation_model_scores,
    )

    test_ensemble_df.to_csv(
        output_folder / "test_ensemble_probabilities.csv",
        index=False,
    )

    ensemble_test_result = evaluate_selected_ensemble_on_test(
        test_ensemble_df=test_ensemble_df,
        selected_ensemble=selected_ensemble,
    )

    test_prediction_df = create_test_prediction_table(
        test_df=test_df,
        test_ensemble_df=test_ensemble_df,
        selected_ensemble=selected_ensemble,
    )

    test_prediction_df.to_csv(
        output_folder / "test_predictions_selected_ensemble.csv",
        index=False,
    )

    final_comparison_df = create_final_comparison_table(
        project_root=project_root,
        selected_ensemble=selected_ensemble,
        ensemble_test_result=ensemble_test_result,
    )

    final_comparison_df.to_csv(
        output_folder / "final_comparison_catboost_vs_selected_ensemble.csv",
        index=False,
    )

    final_results = {
        "model_paths": model_paths,
        "validation_model_scores": validation_model_scores,
        "pr_auc_weights": pr_auc_weights,
        "ensemble_validation_summary": ensemble_validation_summary_df.to_dict(orient="records"),
        "selected_ensemble": selected_ensemble,
        "selected_ensemble_test_result": ensemble_test_result,
    }

    save_json(
        final_results,
        output_folder / "soft_voting_ensemble_results.json",
    )

    summary_path = create_summary_text(
        output_folder=output_folder,
        model_paths=model_paths,
        validation_model_scores=validation_model_scores,
        pr_auc_weights=pr_auc_weights,
        ensemble_validation_summary_df=ensemble_validation_summary_df,
        selected_ensemble=selected_ensemble,
        ensemble_test_result=ensemble_test_result,
        final_comparison_df=final_comparison_df,
    )

    print("\nSTEP 9 COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\nBase model validation probability scores:")
    for model_name, scores in validation_model_scores.items():
        print(
            f"{model_name}: ROC-AUC={round(scores['roc_auc'], 6)}, PR-AUC={round(scores['pr_auc'], 6)}"
        )

    print("\nEnsemble validation summary:")
    print(ensemble_validation_summary_df.to_string(index=False))

    print("\nSelected ensemble:")
    print(pd.DataFrame([selected_ensemble]).to_string(index=False))

    print("\nSelected ensemble test result:")
    print(pd.DataFrame([ensemble_test_result]).to_string(index=False))

    print("\nFinal comparison: CatBoost vs selected ensemble")
    print(final_comparison_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Decide final model. If the ensemble does not beat CatBoost, keep CatBoost as the final model.")


if __name__ == "__main__":
    main()