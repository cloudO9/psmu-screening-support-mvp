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


EXPERIMENTS = [
    {
        "experiment_name": "original_no_class_weight",
        "sampling_method": "none",
        "sampling_ratio": None,
        "class_weight_method": "none",
    },
    {
        "experiment_name": "original_ratio_class_weight",
        "sampling_method": "none",
        "sampling_ratio": None,
        "class_weight_method": "resampled_ratio",
    },
    {
        "experiment_name": "undersample_not_at_risk_5_to_1_no_class_weight",
        "sampling_method": "undersample_not_at_risk",
        "sampling_ratio": 5,
        "class_weight_method": "none",
    },
    {
        "experiment_name": "undersample_not_at_risk_5_to_1_ratio_class_weight",
        "sampling_method": "undersample_not_at_risk",
        "sampling_ratio": 5,
        "class_weight_method": "resampled_ratio",
    },
    {
        "experiment_name": "undersample_not_at_risk_3_to_1_no_class_weight",
        "sampling_method": "undersample_not_at_risk",
        "sampling_ratio": 3,
        "class_weight_method": "none",
    },
    {
        "experiment_name": "undersample_not_at_risk_3_to_1_ratio_class_weight",
        "sampling_method": "undersample_not_at_risk",
        "sampling_ratio": 3,
        "class_weight_method": "resampled_ratio",
    },
    {
        "experiment_name": "oversample_at_risk_3_to_1_no_class_weight",
        "sampling_method": "oversample_at_risk",
        "sampling_ratio": 3,
        "class_weight_method": "none",
    },
    {
        "experiment_name": "oversample_at_risk_3_to_1_ratio_class_weight",
        "sampling_method": "oversample_at_risk",
        "sampling_ratio": 3,
        "class_weight_method": "resampled_ratio",
    },
    {
        "experiment_name": "oversample_at_risk_2_to_1_no_class_weight",
        "sampling_method": "oversample_at_risk",
        "sampling_ratio": 2,
        "class_weight_method": "none",
    },
    {
        "experiment_name": "oversample_at_risk_2_to_1_ratio_class_weight",
        "sampling_method": "oversample_at_risk",
        "sampling_ratio": 2,
        "class_weight_method": "resampled_ratio",
    },
    {
        "experiment_name": "oversample_at_risk_1_to_1_no_class_weight",
        "sampling_method": "oversample_at_risk",
        "sampling_ratio": 1,
        "class_weight_method": "none",
    },
]


def get_project_root():









    return Path(__file__).resolve().parents[3]


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def calculate_class_counts(df):
    not_at_risk_count = int((df[TARGET_COL] == 0).sum())
    at_risk_count = int((df[TARGET_COL] == 1).sum())
    total_count = int(len(df))
    at_risk_percentage = round((at_risk_count / total_count) * 100, 4)

    return {
        "not_at_risk_count": not_at_risk_count,
        "at_risk_count": at_risk_count,
        "total_count": total_count,
        "at_risk_percentage": at_risk_percentage,
    }


def apply_sampling(train_df, sampling_method, sampling_ratio, random_state=42):












    if sampling_method == "none":
        return train_df.copy()

    not_at_risk_df = train_df[train_df[TARGET_COL] == 0].copy()
    at_risk_df = train_df[train_df[TARGET_COL] == 1].copy()

    not_at_risk_count = len(not_at_risk_df)
    at_risk_count = len(at_risk_df)

    if sampling_method == "undersample_not_at_risk":
        target_not_at_risk_count = at_risk_count * sampling_ratio

        sampled_not_at_risk_df = not_at_risk_df.sample(
            n=target_not_at_risk_count,
            replace=False,
            random_state=random_state,
        )

        sampled_df = pd.concat(
            [sampled_not_at_risk_df, at_risk_df],
            axis=0
        )

    elif sampling_method == "oversample_at_risk":
        target_at_risk_count = int(round(not_at_risk_count / sampling_ratio))

        sampled_at_risk_df = at_risk_df.sample(
            n=target_at_risk_count,
            replace=True,
            random_state=random_state,
        )

        sampled_df = pd.concat(
            [not_at_risk_df, sampled_at_risk_df],
            axis=0
        )

    else:
        raise ValueError(f"Unknown sampling method: {sampling_method}")

    sampled_df = sampled_df.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    return sampled_df


def calculate_positive_class_weight(train_df, class_weight_method):
    counts = calculate_class_counts(train_df)

    if class_weight_method == "none":
        return None

    if class_weight_method == "resampled_ratio":
        return counts["not_at_risk_count"] / counts["at_risk_count"]

    raise ValueError(f"Unknown class weight method: {class_weight_method}")


def prepare_catboost_pool(df, features):
    X = df[features].copy()
    y = df[TARGET_COL].astype(int).copy()

    categorical_features = []

    if "Gender" in features:
        X["Gender"] = X["Gender"].astype(str)
        categorical_features.append("Gender")

    pool = Pool(
        data=X,
        label=y,
        cat_features=categorical_features,
    )

    return X, y, pool, categorical_features


def evaluate_at_threshold(y_true, y_probability, threshold):
    y_pred = (y_probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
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
        ascending=[False, False, False]
    ).iloc[0]

    recall_70_candidates = threshold_df[threshold_df["recall"] >= 0.70].copy()

    if len(recall_70_candidates) > 0:
        best_recall_70_row = recall_70_candidates.sort_values(
            ["precision", "f1_score", "threshold"],
            ascending=[False, False, False]
        ).iloc[0]
    else:
        best_recall_70_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False]
        ).iloc[0]

    recall_65_candidates = threshold_df[threshold_df["recall"] >= 0.65].copy()

    if len(recall_65_candidates) > 0:
        best_recall_65_row = recall_65_candidates.sort_values(
            ["precision", "f1_score", "threshold"],
            ascending=[False, False, False]
        ).iloc[0]
    else:
        best_recall_65_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False]
        ).iloc[0]

    recall_60_candidates = threshold_df[threshold_df["recall"] >= 0.60].copy()

    if len(recall_60_candidates) > 0:
        best_recall_60_row = recall_60_candidates.sort_values(
            ["precision", "f1_score", "threshold"],
            ascending=[False, False, False]
        ).iloc[0]
    else:
        best_recall_60_row = threshold_df.sort_values(
            ["recall", "precision", "f1_score"],
            ascending=[False, False, False]
        ).iloc[0]

    return (
        threshold_df,
        best_f1_row.to_dict(),
        best_recall_70_row.to_dict(),
        best_recall_65_row.to_dict(),
        best_recall_60_row.to_dict(),
    )


def train_single_experiment(
    experiment,
    train_df,
    validation_df,
    output_folder,
):
    experiment_name = experiment["experiment_name"]
    sampling_method = experiment["sampling_method"]
    sampling_ratio = experiment["sampling_ratio"]
    class_weight_method = experiment["class_weight_method"]

    sampled_train_df = apply_sampling(
        train_df=train_df,
        sampling_method=sampling_method,
        sampling_ratio=sampling_ratio,
        random_state=42,
    )

    original_counts = calculate_class_counts(train_df)
    sampled_counts = calculate_class_counts(sampled_train_df)

    positive_class_weight = calculate_positive_class_weight(
        sampled_train_df,
        class_weight_method,
    )

    X_train, y_train, train_pool, categorical_features = prepare_catboost_pool(
        sampled_train_df,
        FEATURES,
    )

    X_val, y_val, validation_pool, _ = prepare_catboost_pool(
        validation_df,
        FEATURES,
    )

    model_params = CATBOOST_PARAMS.copy()

    if positive_class_weight is not None:
        model_params["class_weights"] = [1.0, positive_class_weight]

    model = CatBoostClassifier(**model_params)

    model.fit(
        train_pool,
        eval_set=validation_pool,
        use_best_model=True,
    )

    validation_probabilities = model.predict_proba(validation_pool)[:, 1]

    validation_roc_auc = roc_auc_score(y_val, validation_probabilities)
    validation_pr_auc = average_precision_score(y_val, validation_probabilities)

    (
        threshold_df,
        best_f1_row,
        best_recall_70_row,
        best_recall_65_row,
        best_recall_60_row,
    ) = find_best_thresholds(
        y_true=y_val,
        y_probability=validation_probabilities,
    )

    default_050_result = evaluate_at_threshold(
        y_true=y_val,
        y_probability=validation_probabilities,
        threshold=0.50,
    )

    experiment_output_folder = output_folder / experiment_name
    experiment_output_folder.mkdir(parents=True, exist_ok=True)

    sampled_train_distribution_df = pd.DataFrame([
        {
            "stage": "original_training_data",
            **original_counts,
        },
        {
            "stage": "sampled_training_data",
            **sampled_counts,
        },
    ])

    sampled_train_distribution_df.to_csv(
        experiment_output_folder / "training_distribution.csv",
        index=False,
    )

    threshold_df.to_csv(
        experiment_output_folder / "validation_threshold_search.csv",
        index=False,
    )

    validation_predictions_df = pd.DataFrame({
        "y_true": y_val,
        "y_probability": validation_probabilities,
    })

    validation_predictions_df.to_csv(
        experiment_output_folder / "validation_predictions.csv",
        index=False,
    )

    joblib.dump(
        model,
        experiment_output_folder / "model.joblib",
    )

    best_iteration = model.get_best_iteration()
    if best_iteration is None:
        best_iteration = model.tree_count_

    result = {
        "experiment_name": experiment_name,
        "features": FEATURES,
        "sampling_method": sampling_method,
        "sampling_ratio": sampling_ratio,
        "class_weight_method": class_weight_method,
        "positive_class_weight_used": positive_class_weight,
        "categorical_features": categorical_features,
        "original_training_distribution": original_counts,
        "sampled_training_distribution": sampled_counts,
        "best_iteration": int(best_iteration),
        "validation_roc_auc": float(validation_roc_auc),
        "validation_pr_auc": float(validation_pr_auc),
        "default_threshold_0_50": default_050_result,
        "best_f1_threshold": best_f1_row,
        "best_precision_with_recall_at_least_0_70": best_recall_70_row,
        "best_precision_with_recall_at_least_0_65": best_recall_65_row,
        "best_precision_with_recall_at_least_0_60": best_recall_60_row,
    }

    save_json(
        result,
        experiment_output_folder / "balancing_experiment_result.json",
    )

    summary_row = {
        "experiment_name": experiment_name,
        "sampling_method": sampling_method,
        "sampling_ratio": sampling_ratio,
        "class_weight_method": class_weight_method,
        "sampled_not_at_risk_count": sampled_counts["not_at_risk_count"],
        "sampled_at_risk_count": sampled_counts["at_risk_count"],
        "sampled_total_count": sampled_counts["total_count"],
        "sampled_at_risk_percentage": sampled_counts["at_risk_percentage"],
        "positive_class_weight_used": (
            round(positive_class_weight, 6)
            if positive_class_weight is not None
            else "none"
        ),
        "best_iteration": int(best_iteration),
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
    }

    return summary_row


def create_summary_text(output_folder, summary_df):
    best_recall_70 = summary_df.sort_values(
        ["recall_70_rule_f1", "recall_70_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False]
    ).iloc[0]

    best_recall_65 = summary_df.sort_values(
        ["recall_65_rule_f1", "recall_65_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False]
    ).iloc[0]

    best_recall_60 = summary_df.sort_values(
        ["recall_60_rule_f1", "recall_60_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False]
    ).iloc[0]

    best_pr_auc = summary_df.sort_values(
        "validation_pr_auc",
        ascending=False
    ).iloc[0]

    best_roc_auc = summary_df.sort_values(
        "validation_roc_auc",
        ascending=False
    ).iloc[0]

    lines = []

    lines.append("STEP 5 CATBOOST BALANCING EXPERIMENT SUMMARY")
    lines.append("")
    lines.append("Purpose:")
    lines.append("This experiment compares class weighting, undersampling, and oversampling strategies for the final combined CatBoost feature set.")
    lines.append("")
    lines.append("Important methodological note:")
    lines.append("Only the training split was sampled. The validation split was kept unchanged. The test split was not used.")
    lines.append("")
    lines.append("Final combined features used:")
    for feature in FEATURES:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append("Best experiment by recall >= 0.70 rule:")
    lines.append(f"- Experiment: {best_recall_70['experiment_name']}")
    lines.append(f"- Threshold: {best_recall_70['recall_70_rule_threshold']}")
    lines.append(f"- Precision: {best_recall_70['recall_70_rule_precision']}")
    lines.append(f"- Recall: {best_recall_70['recall_70_rule_recall']}")
    lines.append(f"- F1-score: {best_recall_70['recall_70_rule_f1']}")

    lines.append("")
    lines.append("Best experiment by recall >= 0.65 rule:")
    lines.append(f"- Experiment: {best_recall_65['experiment_name']}")
    lines.append(f"- Threshold: {best_recall_65['recall_65_rule_threshold']}")
    lines.append(f"- Precision: {best_recall_65['recall_65_rule_precision']}")
    lines.append(f"- Recall: {best_recall_65['recall_65_rule_recall']}")
    lines.append(f"- F1-score: {best_recall_65['recall_65_rule_f1']}")

    lines.append("")
    lines.append("Best experiment by recall >= 0.60 rule:")
    lines.append(f"- Experiment: {best_recall_60['experiment_name']}")
    lines.append(f"- Threshold: {best_recall_60['recall_60_rule_threshold']}")
    lines.append(f"- Precision: {best_recall_60['recall_60_rule_precision']}")
    lines.append(f"- Recall: {best_recall_60['recall_60_rule_recall']}")
    lines.append(f"- F1-score: {best_recall_60['recall_60_rule_f1']}")

    lines.append("")
    lines.append("Best experiment by validation PR-AUC:")
    lines.append(f"- Experiment: {best_pr_auc['experiment_name']}")
    lines.append(f"- PR-AUC: {best_pr_auc['validation_pr_auc']}")

    lines.append("")
    lines.append("Best experiment by validation ROC-AUC:")
    lines.append(f"- Experiment: {best_roc_auc['experiment_name']}")
    lines.append(f"- ROC-AUC: {best_roc_auc['validation_roc_auc']}")

    lines.append("")
    lines.append("Next action:")
    lines.append("Use these validation results to choose which CatBoost balancing strategy should be tested on the final test set after model comparison.")

    summary_path = output_folder / "step5_catboost_balancing_experiment_summary.txt"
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
        / "catboost_balancing_experiments"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for experiment in EXPERIMENTS:
        print(f"\nRunning experiment: {experiment['experiment_name']}")
        print(f"Sampling method: {experiment['sampling_method']}")
        print(f"Sampling ratio: {experiment['sampling_ratio']}")
        print(f"Class weight method: {experiment['class_weight_method']}")

        summary_row = train_single_experiment(
            experiment=experiment,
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
        output_folder / "catboost_balancing_experiment_summary.csv",
        index=False,
    )

    summary_path = create_summary_text(
        output_folder,
        summary_df,
    )

    print("\nSTEP 5 COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\nCatBoost balancing experiment summary:")
    print(summary_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Review the validation results. Then decide which balancing strategy should move forward to XGBoost and Random Forest comparison.")


if __name__ == "__main__":
    main()