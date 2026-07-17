from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib

from catboost import CatBoostClassifier, Pool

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

FEATURE_SETS = {
    "current_all_8_combined_features": [
        "C37_weekday_sum",
        "C37_weekend_sum",
        "Weekly_SNS_time2",
        "SNS_use",
        "Age",
        "Gender",
        "RSES_sum",
        "CESD_sum",
    ],
    "top_features_from_combined_ranking": [
        "Weekly_SNS_time2",
        "CESD_sum",
        "RSES_sum",
        "Gender",
        "C37_weekend_sum",
    ],
    "top_5_catboost_importance": [
        "Weekly_SNS_time2",
        "CESD_sum",
        "RSES_sum",
        "Gender",
        "C37_weekend_sum",
    ],
    "top_5_permutation_importance": [
        "CESD_sum",
        "Weekly_SNS_time2",
        "SNS_use",
        "C37_weekend_sum",
        "C37_weekday_sum",
    ],
}

CATBOOST_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "iterations": 1000,
    "depth": 4,
    "learning_rate": 0.03,
    "l2_leaf_reg": 5,
    "random_seed": 42,
    "verbose": False,
    "early_stopping_rounds": 50,
}


def get_project_root():









    return Path(__file__).resolve().parents[3]


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def calculate_ratio_class_weight(y_train):
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    positive_class_weight = negative_count / positive_count

    return negative_count, positive_count, positive_class_weight


def prepare_catboost_data(train_df, validation_df, features):
    X_train = train_df[features].copy()
    y_train = train_df[TARGET_COL].astype(int).copy()

    X_val = validation_df[features].copy()
    y_val = validation_df[TARGET_COL].astype(int).copy()

    categorical_features = []

    if "Gender" in features:
        X_train["Gender"] = X_train["Gender"].astype(str)
        X_val["Gender"] = X_val["Gender"].astype(str)
        categorical_features.append("Gender")

    return X_train, y_train, X_val, y_val, categorical_features


def evaluate_at_threshold(y_true, y_probability, threshold):
    y_pred = (y_probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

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
        result = evaluate_at_threshold(y_true, y_probability, threshold)
        rows.append(result)

    threshold_df = pd.DataFrame(rows)

    best_f1_row = threshold_df.sort_values(
        ["f1_score", "recall", "precision"],
        ascending=[False, False, False]
    ).iloc[0]

    recall_65_candidates = threshold_df[threshold_df["recall"] >= 0.65].copy()

    if len(recall_65_candidates) > 0:
        best_precision_recall_65_row = recall_65_candidates.sort_values(
            ["precision", "f1_score", "threshold"],
            ascending=[False, False, False]
        ).iloc[0]
    else:
        best_precision_recall_65_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False]
        ).iloc[0]

    recall_60_candidates = threshold_df[threshold_df["recall"] >= 0.60].copy()

    if len(recall_60_candidates) > 0:
        best_precision_recall_60_row = recall_60_candidates.sort_values(
            ["precision", "f1_score", "threshold"],
            ascending=[False, False, False]
        ).iloc[0]
    else:
        best_precision_recall_60_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False]
        ).iloc[0]

    return (
        threshold_df,
        best_f1_row.to_dict(),
        best_precision_recall_65_row.to_dict(),
        best_precision_recall_60_row.to_dict(),
    )


def train_and_evaluate_feature_set(
    feature_set_name,
    features,
    train_df,
    validation_df,
    output_folder,
):
    X_train, y_train, X_val, y_val, categorical_features = prepare_catboost_data(
        train_df,
        validation_df,
        features,
    )

    negative_count, positive_count, positive_class_weight = calculate_ratio_class_weight(y_train)

    model_params = CATBOOST_PARAMS.copy()
    model_params["class_weights"] = [1.0, positive_class_weight]

    train_pool = Pool(
        data=X_train,
        label=y_train,
        cat_features=categorical_features,
    )

    validation_pool = Pool(
        data=X_val,
        label=y_val,
        cat_features=categorical_features,
    )

    model = CatBoostClassifier(**model_params)

    model.fit(
        train_pool,
        eval_set=validation_pool,
        use_best_model=True,
    )

    validation_probabilities = model.predict_proba(X_val)[:, 1]

    validation_roc_auc = roc_auc_score(y_val, validation_probabilities)
    validation_pr_auc = average_precision_score(y_val, validation_probabilities)

    threshold_df, best_f1_row, best_recall_65_row, best_recall_60_row = find_best_thresholds(
        y_val,
        validation_probabilities,
    )

    default_050_result = evaluate_at_threshold(y_val, validation_probabilities, 0.50)

    feature_output_folder = output_folder / feature_set_name
    feature_output_folder.mkdir(parents=True, exist_ok=True)

    threshold_df.to_csv(
        feature_output_folder / "validation_threshold_search.csv",
        index=False,
    )

    validation_predictions_df = pd.DataFrame({
        "y_true": y_val,
        "y_probability": validation_probabilities,
    })

    validation_predictions_df.to_csv(
        feature_output_folder / "validation_predictions.csv",
        index=False,
    )

    joblib.dump(
        model,
        feature_output_folder / "model.joblib",
    )

    result = {
        "feature_set_name": feature_set_name,
        "features": features,
        "number_of_features": len(features),
        "categorical_features": categorical_features,
        "train_not_at_risk_count": negative_count,
        "train_at_risk_count": positive_count,
        "positive_class_weight": positive_class_weight,
        "best_iteration": int(model.get_best_iteration()),
        "validation_roc_auc": float(validation_roc_auc),
        "validation_pr_auc": float(validation_pr_auc),
        "default_threshold_0_50": default_050_result,
        "best_f1_threshold": best_f1_row,
        "best_precision_with_recall_at_least_0_65": best_recall_65_row,
        "best_precision_with_recall_at_least_0_60": best_recall_60_row,
    }

    save_json(
        result,
        feature_output_folder / "feature_set_result.json",
    )

    summary_row = {
        "feature_set_name": feature_set_name,
        "number_of_features": len(features),
        "features": ", ".join(features),
        "positive_class_weight": round(positive_class_weight, 6),
        "best_iteration": int(model.get_best_iteration()),
        "validation_roc_auc": round(validation_roc_auc, 6),
        "validation_pr_auc": round(validation_pr_auc, 6),

        "threshold_0_50_accuracy": round(default_050_result["accuracy"], 6),
        "threshold_0_50_precision": round(default_050_result["precision"], 6),
        "threshold_0_50_recall": round(default_050_result["recall"], 6),
        "threshold_0_50_f1": round(default_050_result["f1_score"], 6),

        "best_f1_threshold": round(best_f1_row["threshold"], 2),
        "best_f1_precision": round(best_f1_row["precision"], 6),
        "best_f1_recall": round(best_f1_row["recall"], 6),
        "best_f1_score": round(best_f1_row["f1_score"], 6),

        "recall_65_rule_threshold": round(best_recall_65_row["threshold"], 2),
        "recall_65_rule_precision": round(best_recall_65_row["precision"], 6),
        "recall_65_rule_recall": round(best_recall_65_row["recall"], 6),
        "recall_65_rule_f1": round(best_recall_65_row["f1_score"], 6),

        "recall_60_rule_threshold": round(best_recall_60_row["threshold"], 2),
        "recall_60_rule_precision": round(best_recall_60_row["precision"], 6),
        "recall_60_rule_recall": round(best_recall_60_row["recall"], 6),
        "recall_60_rule_f1": round(best_recall_60_row["f1_score"], 6),
    }

    return summary_row


def create_summary_text(output_folder, summary_df):
    best_by_recall_65 = summary_df.sort_values(
        ["recall_65_rule_f1", "recall_65_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False]
    ).iloc[0]

    best_by_pr_auc = summary_df.sort_values(
        "validation_pr_auc",
        ascending=False
    ).iloc[0]

    best_by_roc_auc = summary_df.sort_values(
        "validation_roc_auc",
        ascending=False
    ).iloc[0]

    lines = []

    lines.append("STEP 4 CATBOOST FEATURE-SET EXPERIMENT SUMMARY")
    lines.append("")
    lines.append("Purpose:")
    lines.append("This experiment compares the current combined feature set against candidate reduced feature sets.")
    lines.append("")
    lines.append("Important methodological note:")
    lines.append("Only the training and validation splits were used. The test set was not used in this feature-selection experiment.")
    lines.append("")
    lines.append("Best feature set by recall >= 0.65 rule:")
    lines.append(f"- Feature set: {best_by_recall_65['feature_set_name']}")
    lines.append(f"- Threshold: {best_by_recall_65['recall_65_rule_threshold']}")
    lines.append(f"- Precision: {best_by_recall_65['recall_65_rule_precision']}")
    lines.append(f"- Recall: {best_by_recall_65['recall_65_rule_recall']}")
    lines.append(f"- F1-score: {best_by_recall_65['recall_65_rule_f1']}")
    lines.append("")
    lines.append("Best feature set by validation PR-AUC:")
    lines.append(f"- Feature set: {best_by_pr_auc['feature_set_name']}")
    lines.append(f"- PR-AUC: {best_by_pr_auc['validation_pr_auc']}")
    lines.append("")
    lines.append("Best feature set by validation ROC-AUC:")
    lines.append(f"- Feature set: {best_by_roc_auc['feature_set_name']}")
    lines.append(f"- ROC-AUC: {best_by_roc_auc['validation_roc_auc']}")
    lines.append("")
    lines.append("Next action:")
    lines.append("Use these validation results to decide whether to keep all 8 features or move forward with a reduced feature set.")

    summary_path = output_folder / "step4_catboost_feature_set_experiment_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    split_folder = project_root / "data" / "processed" / "shared_splits"

    train_path = split_folder / "train.csv"
    validation_path = split_folder / "validation.csv"

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    output_folder = (
        project_root
        / "outputs"
        / "models"
        / "catboost_feature_set_experiments"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for feature_set_name, features in FEATURE_SETS.items():
        print(f"\nTraining CatBoost feature set: {feature_set_name}")
        print(f"Features: {features}")

        summary_row = train_and_evaluate_feature_set(
            feature_set_name=feature_set_name,
            features=features,
            train_df=train_df,
            validation_df=validation_df,
            output_folder=output_folder,
        )

        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        ["recall_65_rule_f1", "recall_65_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    summary_df.to_csv(
        output_folder / "feature_set_experiment_summary.csv",
        index=False,
    )

    summary_path = create_summary_text(
        output_folder,
        summary_df,
    )

    print("\nSTEP 4 COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\nFeature-set experiment summary:")
    print(summary_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Review the validation results. Then decide whether to keep all 8 features or use a reduced feature set for the balancing experiments.")


if __name__ == "__main__":
    main()