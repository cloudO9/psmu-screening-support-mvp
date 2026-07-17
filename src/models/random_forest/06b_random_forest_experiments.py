from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier


warnings.filterwarnings("ignore")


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

NUMERIC_FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_SNS_time2",
    "SNS_use",
    "Age",
    "RSES_sum",
    "CESD_sum",
]

CATEGORICAL_FEATURES = ["Gender"]


BALANCING_EXPERIMENTS = [
    {
        "experiment_name": "random_forest_original_ratio_weight",
        "sampling_method": "none",
        "sampling_ratio": None,
        "class_weight_method": "ratio",
    },
    {
        "experiment_name": "random_forest_undersample_3_to_1_ratio_weight",
        "sampling_method": "undersample_not_at_risk",
        "sampling_ratio": 3,
        "class_weight_method": "ratio",
    },
    {
        "experiment_name": "random_forest_undersample_3_to_1_no_weight",
        "sampling_method": "undersample_not_at_risk",
        "sampling_ratio": 3,
        "class_weight_method": "none",
    },
    {
        "experiment_name": "random_forest_undersample_5_to_1_no_weight",
        "sampling_method": "undersample_not_at_risk",
        "sampling_ratio": 5,
        "class_weight_method": "none",
    },
    {
        "experiment_name": "random_forest_oversample_1_to_1_no_weight",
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


def create_one_hot_encoder():





    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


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
            axis=0,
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
            axis=0,
        )

    else:
        raise ValueError(f"Unknown sampling method: {sampling_method}")

    sampled_df = sampled_df.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    return sampled_df


def calculate_class_weight(df, class_weight_method):
    if class_weight_method == "none":
        return None

    if class_weight_method == "ratio":
        counts = calculate_class_counts(df)
        positive_weight = counts["not_at_risk_count"] / counts["at_risk_count"]

        return {
            0: 1.0,
            1: positive_weight,
        }

    raise ValueError(f"Unknown class weight method: {class_weight_method}")


def create_preprocessor():
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", create_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    return preprocessor


def build_random_forest_model(class_weight):
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=6,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
        class_weight=class_weight,
    )

    return model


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
            ["precision", "f1_score", "threshold"],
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
            ["precision", "f1_score", "threshold"],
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
            ["precision", "f1_score", "threshold"],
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


def train_single_random_forest_experiment(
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

    class_weight = calculate_class_weight(
        sampled_train_df,
        class_weight_method,
    )

    if class_weight is None:
        positive_class_weight_used = "none"
    else:
        positive_class_weight_used = class_weight[1]

    X_train = sampled_train_df[FEATURES].copy()
    y_train = sampled_train_df[TARGET_COL].astype(int).copy()

    X_val = validation_df[FEATURES].copy()
    y_val = validation_df[TARGET_COL].astype(int).copy()

    preprocessor = create_preprocessor()
    model = build_random_forest_model(class_weight)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    validation_probabilities = pipeline.predict_proba(X_val)[:, 1]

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
        pipeline,
        experiment_output_folder / "model_pipeline.joblib",
    )

    result = {
        "model_name": "random_forest",
        "experiment_name": experiment_name,
        "features": FEATURES,
        "sampling_method": sampling_method,
        "sampling_ratio": sampling_ratio,
        "class_weight_method": class_weight_method,
        "positive_class_weight_used": (
            None if positive_class_weight_used == "none" else positive_class_weight_used
        ),
        "original_training_distribution": original_counts,
        "sampled_training_distribution": sampled_counts,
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
        experiment_output_folder / "random_forest_experiment_result.json",
    )

    summary_row = {
        "model_name": "random_forest",
        "experiment_name": experiment_name,
        "sampling_method": sampling_method,
        "sampling_ratio": sampling_ratio,
        "class_weight_method": class_weight_method,
        "sampled_not_at_risk_count": sampled_counts["not_at_risk_count"],
        "sampled_at_risk_count": sampled_counts["at_risk_count"],
        "sampled_total_count": sampled_counts["total_count"],
        "sampled_at_risk_percentage": sampled_counts["at_risk_percentage"],
        "positive_class_weight_used": (
            round(positive_class_weight_used, 6)
            if positive_class_weight_used != "none"
            else "none"
        ),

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
        ascending=[False, False, False],
    ).iloc[0]

    best_recall_65 = summary_df.sort_values(
        ["recall_65_rule_f1", "recall_65_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False],
    ).iloc[0]

    best_recall_60 = summary_df.sort_values(
        ["recall_60_rule_f1", "recall_60_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False],
    ).iloc[0]

    best_pr_auc = summary_df.sort_values(
        "validation_pr_auc",
        ascending=False,
    ).iloc[0]

    best_roc_auc = summary_df.sort_values(
        "validation_roc_auc",
        ascending=False,
    ).iloc[0]

    lines = []

    lines.append("STEP 6B RANDOM FOREST EXPERIMENT SUMMARY")
    lines.append("")
    lines.append("Purpose:")
    lines.append("This experiment evaluates Random Forest using the final combined feature set and selected balancing strategies.")
    lines.append("")
    lines.append("Important methodological note:")
    lines.append("Only training and validation splits were used. The test split was not used.")
    lines.append("")
    lines.append("Final combined features used:")
    for feature in FEATURES:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append("Best Random Forest experiment by recall >= 0.70 rule:")
    lines.append(f"- Experiment: {best_recall_70['experiment_name']}")
    lines.append(f"- Threshold: {best_recall_70['recall_70_rule_threshold']}")
    lines.append(f"- Precision: {best_recall_70['recall_70_rule_precision']}")
    lines.append(f"- Recall: {best_recall_70['recall_70_rule_recall']}")
    lines.append(f"- F1-score: {best_recall_70['recall_70_rule_f1']}")

    lines.append("")
    lines.append("Best Random Forest experiment by recall >= 0.65 rule:")
    lines.append(f"- Experiment: {best_recall_65['experiment_name']}")
    lines.append(f"- Threshold: {best_recall_65['recall_65_rule_threshold']}")
    lines.append(f"- Precision: {best_recall_65['recall_65_rule_precision']}")
    lines.append(f"- Recall: {best_recall_65['recall_65_rule_recall']}")
    lines.append(f"- F1-score: {best_recall_65['recall_65_rule_f1']}")

    lines.append("")
    lines.append("Best Random Forest experiment by recall >= 0.60 rule:")
    lines.append(f"- Experiment: {best_recall_60['experiment_name']}")
    lines.append(f"- Threshold: {best_recall_60['recall_60_rule_threshold']}")
    lines.append(f"- Precision: {best_recall_60['recall_60_rule_precision']}")
    lines.append(f"- Recall: {best_recall_60['recall_60_rule_recall']}")
    lines.append(f"- F1-score: {best_recall_60['recall_60_rule_f1']}")

    lines.append("")
    lines.append("Best Random Forest experiment by validation PR-AUC:")
    lines.append(f"- Experiment: {best_pr_auc['experiment_name']}")
    lines.append(f"- PR-AUC: {best_pr_auc['validation_pr_auc']}")

    lines.append("")
    lines.append("Best Random Forest experiment by validation ROC-AUC:")
    lines.append(f"- Experiment: {best_roc_auc['experiment_name']}")
    lines.append(f"- ROC-AUC: {best_roc_auc['validation_roc_auc']}")

    lines.append("")
    lines.append("Next action:")
    lines.append("Compare CatBoost, XGBoost, and Random Forest validation results before deciding whether ensembling is worth testing.")

    summary_path = output_folder / "step6b_random_forest_summary.txt"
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
        / "random_forest_experiments"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for experiment in BALANCING_EXPERIMENTS:
        print("\nRunning Random Forest experiment")
        print(f"Experiment: {experiment['experiment_name']}")
        print(f"Sampling method: {experiment['sampling_method']}")
        print(f"Sampling ratio: {experiment['sampling_ratio']}")
        print(f"Class weight method: {experiment['class_weight_method']}")

        summary_row = train_single_random_forest_experiment(
            experiment=experiment,
            train_df=train_df,
            validation_df=validation_df,
            output_folder=output_folder,
        )

        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        ["recall_65_rule_f1", "recall_65_rule_precision", "validation_pr_auc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    summary_df.to_csv(
        output_folder / "random_forest_experiment_summary.csv",
        index=False,
    )

    summary_path = create_summary_text(
        output_folder,
        summary_df,
    )

    print("\nSTEP 6B COMPLETED")
    print("\nSaved outputs to:")
    print(output_folder)

    print("\nRandom Forest experiment summary:")
    print(summary_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Run Step 7: compare CatBoost, XGBoost, and Random Forest validation results.")


if __name__ == "__main__":
    main()