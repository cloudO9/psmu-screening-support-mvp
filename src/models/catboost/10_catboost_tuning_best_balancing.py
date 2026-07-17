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

SAMPLING_METHOD = "undersample_not_at_risk"
SAMPLING_RATIO = 3

TUNING_CONFIGS = [
    {
        "config_name": "baseline_step5_config",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "shallower_lower_lr",
        "depth": 3,
        "learning_rate": 0.02,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "shallower_medium_lr",
        "depth": 3,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "shallower_stronger_regularisation",
        "depth": 3,
        "learning_rate": 0.03,
        "l2_leaf_reg": 7,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "baseline_lower_lr",
        "depth": 4,
        "learning_rate": 0.02,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "baseline_higher_lr",
        "depth": 4,
        "learning_rate": 0.05,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "baseline_weaker_regularisation",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 3,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "baseline_stronger_regularisation",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 7,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "deeper_stronger_regularisation",
        "depth": 5,
        "learning_rate": 0.03,
        "l2_leaf_reg": 7,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "deeper_lower_lr",
        "depth": 5,
        "learning_rate": 0.02,
        "l2_leaf_reg": 7,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "more_randomisation",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 2,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "less_randomisation",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 0.5,
        "bagging_temperature": 1,
        "border_count": 128,
    },
    {
        "config_name": "lower_bagging_temperature",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 0.5,
        "border_count": 128,
    },
    {
        "config_name": "higher_bagging_temperature",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 2,
        "border_count": 128,
    },
    {
        "config_name": "lower_border_count",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 64,
    },
    {
        "config_name": "higher_border_count",
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1,
        "border_count": 254,
    },
]


BASE_CATBOOST_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "iterations": 1500,
    "random_seed": 42,
    "verbose": False,
    "early_stopping_rounds": 75,
    "bootstrap_type": "Bayesian",
}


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


def apply_undersampling(train_df, sampling_ratio, random_state=42):
    not_at_risk_df = train_df[train_df[TARGET_COL] == 0].copy()
    at_risk_df = train_df[train_df[TARGET_COL] == 1].copy()

    target_not_at_risk_count = len(at_risk_df) * sampling_ratio

    sampled_not_at_risk_df = not_at_risk_df.sample(
        n=target_not_at_risk_count,
        replace=False,
        random_state=random_state,
    )

    sampled_df = pd.concat(
        [sampled_not_at_risk_df, at_risk_df],
        axis=0,
    )

    sampled_df = sampled_df.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    return sampled_df


def calculate_positive_class_weight(train_df):
    counts = calculate_class_counts(train_df)
    return counts["not_at_risk_count"] / counts["at_risk_count"]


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


def load_previous_best_validation_result(project_root):
    previous_summary_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_balancing_experiments"
        / "catboost_balancing_experiment_summary.csv"
    )

    if not previous_summary_path.exists():
        return None

    df = pd.read_csv(previous_summary_path)

    previous_best = df[
        df["experiment_name"] == "undersample_not_at_risk_3_to_1_ratio_class_weight"
    ].copy()

    if len(previous_best) == 0:
        return None

    return previous_best.iloc[0].to_dict()


def train_single_config(
    config,
    sampled_train_df,
    validation_df,
    positive_class_weight,
    output_folder,
):
    config_name = config["config_name"]

    X_train, y_train, train_pool = prepare_catboost_pool(sampled_train_df)
    X_val, y_val, validation_pool = prepare_catboost_pool(validation_df)

    params = BASE_CATBOOST_PARAMS.copy()

    params.update({
        "depth": config["depth"],
        "learning_rate": config["learning_rate"],
        "l2_leaf_reg": config["l2_leaf_reg"],
        "random_strength": config["random_strength"],
        "bagging_temperature": config["bagging_temperature"],
        "border_count": config["border_count"],
        "class_weights": [1.0, positive_class_weight],
    })

    model = CatBoostClassifier(**params)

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

    config_output_folder = output_folder / config_name
    config_output_folder.mkdir(parents=True, exist_ok=True)

    threshold_df.to_csv(
        config_output_folder / "validation_threshold_search.csv",
        index=False,
    )

    validation_predictions_df = pd.DataFrame({
        "y_true": y_val,
        "y_probability": validation_probabilities,
    })

    validation_predictions_df.to_csv(
        config_output_folder / "validation_predictions.csv",
        index=False,
    )

    joblib.dump(
        model,
        config_output_folder / "model.joblib",
    )

    best_iteration = model.get_best_iteration()

    if best_iteration is None:
        best_iteration = model.tree_count_

    result = {
        "config": config,
        "features": FEATURES,
        "sampling_method": SAMPLING_METHOD,
        "sampling_ratio": SAMPLING_RATIO,
        "positive_class_weight": positive_class_weight,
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
        config_output_folder / "tuning_result.json",
    )

    summary_row = {
        "config_name": config_name,
        "depth": config["depth"],
        "learning_rate": config["learning_rate"],
        "l2_leaf_reg": config["l2_leaf_reg"],
        "random_strength": config["random_strength"],
        "bagging_temperature": config["bagging_temperature"],
        "border_count": config["border_count"],
        "positive_class_weight": round(positive_class_weight, 6),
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


def copy_best_model(best_config_name, output_folder):
    best_model_path = output_folder / best_config_name / "model.joblib"
    selected_model_path = output_folder / "selected_best_tuned_catboost_model.joblib"

    model = joblib.load(best_model_path)
    joblib.dump(model, selected_model_path)

    return selected_model_path


def create_summary_text(
    output_folder,
    sampled_counts,
    previous_best,
    tuning_summary_df,
    selected_model_path,
):
    best_row = tuning_summary_df.iloc[0]

    lines = []

    lines.append("STEP 10 CATBOOST TUNING WITH BEST BALANCING SUMMARY")
    lines.append("")
    lines.append("Purpose:")
    lines.append("This step retunes CatBoost using the current best balancing setup: undersampling not-at-risk cases to 3:1 with ratio-based class weighting.")
    lines.append("")
    lines.append("Methodological note:")
    lines.append("Only training and validation splits were used. The test set was not used in this tuning step.")
    lines.append("")
    lines.append("Training distribution after sampling:")
    lines.append(f"- Not at risk: {sampled_counts['not_at_risk_count']}")
    lines.append(f"- At risk: {sampled_counts['at_risk_count']}")
    lines.append(f"- Total: {sampled_counts['total_count']}")
    lines.append(f"- At-risk percentage: {sampled_counts['at_risk_percentage']}")

    lines.append("")
    lines.append("Best tuned configuration by recall >= 0.65 rule:")
    lines.append(f"- Config: {best_row['config_name']}")
    lines.append(f"- Depth: {best_row['depth']}")
    lines.append(f"- Learning rate: {best_row['learning_rate']}")
    lines.append(f"- L2 leaf regularisation: {best_row['l2_leaf_reg']}")
    lines.append(f"- Random strength: {best_row['random_strength']}")
    lines.append(f"- Bagging temperature: {best_row['bagging_temperature']}")
    lines.append(f"- Border count: {best_row['border_count']}")
    lines.append(f"- Best iteration: {best_row['best_iteration']}")

    lines.append("")
    lines.append("Best tuned validation result:")
    lines.append(f"- Threshold: {best_row['recall_65_rule_threshold']}")
    lines.append(f"- Precision: {best_row['recall_65_rule_precision']}")
    lines.append(f"- Recall: {best_row['recall_65_rule_recall']}")
    lines.append(f"- F1-score: {best_row['recall_65_rule_f1']}")
    lines.append(f"- ROC-AUC: {best_row['validation_roc_auc']}")
    lines.append(f"- PR-AUC: {best_row['validation_pr_auc']}")

    if previous_best is not None:
        lines.append("")
        lines.append("Previous best CatBoost balancing validation result:")
        lines.append(f"- Experiment: {previous_best['experiment_name']}")
        lines.append(f"- Threshold: {previous_best['recall_65_rule_threshold']}")
        lines.append(f"- Precision: {previous_best['recall_65_rule_precision']}")
        lines.append(f"- Recall: {previous_best['recall_65_rule_recall']}")
        lines.append(f"- F1-score: {previous_best['recall_65_rule_f1']}")
        lines.append(f"- ROC-AUC: {previous_best['validation_roc_auc']}")
        lines.append(f"- PR-AUC: {previous_best['validation_pr_auc']}")

    lines.append("")
    lines.append(f"Selected tuned model saved to: {selected_model_path}")
    lines.append("")
    lines.append("Next action:")
    lines.append("If the tuned model improves validation performance, evaluate it once on the test set. If it does not improve meaningfully, keep the previous CatBoost model.")

    summary_path = output_folder / "step10_catboost_tuning_best_balancing_summary.txt"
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
        / "catboost_tuning_best_balancing"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    sampled_train_df = apply_undersampling(
        train_df=train_df,
        sampling_ratio=SAMPLING_RATIO,
        random_state=42,
    )

    original_counts = calculate_class_counts(train_df)
    sampled_counts = calculate_class_counts(sampled_train_df)

    positive_class_weight = calculate_positive_class_weight(sampled_train_df)

    training_distribution_df = pd.DataFrame([
        {
            "stage": "original_training_data",
            **original_counts,
        },
        {
            "stage": "sampled_training_data",
            **sampled_counts,
        },
    ])

    training_distribution_df.to_csv(
        output_folder / "training_distribution.csv",
        index=False,
    )

    tuning_rows = []

    for config in TUNING_CONFIGS:
        print("\nRunning CatBoost tuning config")
        print(f"Config: {config['config_name']}")
        print(config)

        summary_row = train_single_config(
            config=config,
            sampled_train_df=sampled_train_df,
            validation_df=validation_df,
            positive_class_weight=positive_class_weight,
            output_folder=output_folder,
        )

        tuning_rows.append(summary_row)

    tuning_summary_df = pd.DataFrame(tuning_rows)

    tuning_summary_df = tuning_summary_df.sort_values(
        [
            "recall_65_rule_f1",
            "recall_65_rule_precision",
            "validation_pr_auc",
            "validation_roc_auc",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    tuning_summary_df["rank_by_screening_rule"] = range(1, len(tuning_summary_df) + 1)

    tuning_summary_df.to_csv(
        output_folder / "catboost_tuning_best_balancing_summary.csv",
        index=False,
    )

    previous_best = load_previous_best_validation_result(project_root)

    best_config_name = tuning_summary_df.iloc[0]["config_name"]
    selected_model_path = copy_best_model(best_config_name, output_folder)

    selected_config = tuning_summary_df.iloc[0].to_dict()

    save_json(
        selected_config,
        output_folder / "selected_best_tuned_catboost_config.json",
    )

    summary_path = create_summary_text(
        output_folder=output_folder,
        sampled_counts=sampled_counts,
        previous_best=previous_best,
        tuning_summary_df=tuning_summary_df,
        selected_model_path=selected_model_path,
    )

    print("\nSTEP 10 COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\nTraining distribution:")
    print(training_distribution_df.to_string(index=False))

    print("\nTop tuned CatBoost configurations:")
    print(tuning_summary_df[[
        "rank_by_screening_rule",
        "config_name",
        "depth",
        "learning_rate",
        "l2_leaf_reg",
        "random_strength",
        "bagging_temperature",
        "border_count",
        "best_iteration",
        "validation_roc_auc",
        "validation_pr_auc",
        "recall_65_rule_threshold",
        "recall_65_rule_precision",
        "recall_65_rule_recall",
        "recall_65_rule_f1",
    ]].head(10).to_string(index=False))

    if previous_best is not None:
        print("\nPrevious best CatBoost balancing result:")
        previous_display = {
            "experiment_name": previous_best["experiment_name"],
            "validation_roc_auc": previous_best["validation_roc_auc"],
            "validation_pr_auc": previous_best["validation_pr_auc"],
            "recall_65_rule_threshold": previous_best["recall_65_rule_threshold"],
            "recall_65_rule_precision": previous_best["recall_65_rule_precision"],
            "recall_65_rule_recall": previous_best["recall_65_rule_recall"],
            "recall_65_rule_f1": previous_best["recall_65_rule_f1"],
        }
        print(pd.DataFrame([previous_display]).to_string(index=False))

    print("\nSelected tuned model path:")
    print(selected_model_path)

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Compare the tuned validation result against the previous best CatBoost result. Then decide whether to test the tuned model on the test set.")


if __name__ == "__main__":
    main()