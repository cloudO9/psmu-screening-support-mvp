




















from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COL = "target_at_risk"
SOURCE_ID_COL = "source_row_id"
RANDOM_STATE = 42
UNDERSAMPLE_MAJORITY_TO_MINORITY_RATIO = 3
CATBOOST_POSITIVE_CLASS_WEIGHT_AFTER_SAMPLING = 3.0
RECALL_FLOOR_FOR_THRESHOLD_SELECTION = 0.60


@dataclass(frozen=True)
class FeatureSet:
    name: str
    purpose: str
    features: list[str]


def load_feature_sets(path: Path) -> list[FeatureSet]:
    df = pd.read_csv(path)
    feature_sets: list[FeatureSet] = []
    for _, row in df.iterrows():
        raw_features = str(row["features"]).strip()
        features = [feature.strip() for feature in raw_features.split(";") if feature.strip()]
        feature_sets.append(
            FeatureSet(
                name=str(row["feature_set_name"]),
                purpose=str(row["purpose"]),
                features=features,
            )
        )
    return feature_sets


def validate_feature_set(feature_set: FeatureSet, train_df: pd.DataFrame, val_df: pd.DataFrame) -> list[str]:
    missing_train = [col for col in feature_set.features if col not in train_df.columns]
    missing_val = [col for col in feature_set.features if col not in val_df.columns]
    if missing_train or missing_val:
        raise ValueError(
            f"Feature set '{feature_set.name}' contains missing columns. "
            f"Missing in train: {missing_train}. Missing in validation: {missing_val}."
        )
    if any(col in {"FB1", "FB2", "FB3", "FB4", "FB5", "FB6", "bsmas_total", TARGET_COL} for col in feature_set.features):
        raise ValueError(f"Feature set '{feature_set.name}' contains target-defining or target columns.")
    return feature_set.features


def infer_categorical_features(features: list[str]) -> list[str]:


    return [col for col in features if col == "Gender"]


def prepare_catboost_frame(df: pd.DataFrame, features: list[str], categorical_features: list[str]) -> pd.DataFrame:
    X = df[features].copy()
    for col in features:
        if col in categorical_features:
            X[col] = X[col].astype("object").where(X[col].notna(), "MISSING").astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X


def undersample_training_data(
    X: pd.DataFrame,
    y: pd.Series,
    majority_to_minority_ratio: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    y = y.astype(int)
    positive_index = y[y == 1].index
    negative_index = y[y == 0].index

    requested_negative_count = len(positive_index) * majority_to_minority_ratio
    sampled_negative_count = min(len(negative_index), requested_negative_count)

    sampled_negative_index = pd.Index(negative_index).to_series().sample(
        n=sampled_negative_count,
        random_state=random_state,
        replace=False,
    ).index

    sampled_index = pd.Index(list(positive_index) + list(sampled_negative_index))
    sampled_index = sampled_index.to_series().sample(frac=1.0, random_state=random_state).index

    X_sampled = X.loc[sampled_index].copy()
    y_sampled = y.loc[sampled_index].copy()

    metadata = {
        "original_negative_count": int(len(negative_index)),
        "original_positive_count": int(len(positive_index)),
        "sampled_negative_count": int((y_sampled == 0).sum()),
        "sampled_positive_count": int((y_sampled == 1).sum()),
        "sampled_majority_to_minority_ratio": float((y_sampled == 0).sum() / max((y_sampled == 1).sum(), 1)),
    }
    return X_sampled, y_sampled, metadata


def threshold_search(y_true: np.ndarray, scores: np.ndarray, recall_floor: float) -> tuple[float, dict[str, Any], pd.DataFrame]:
    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        y_pred = (scores >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        beta = 2.0
        if precision == 0 and recall == 0:
            f2 = 0.0
        else:
            f2 = (1 + beta**2) * precision * recall / ((beta**2 * precision) + recall)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "f2": float(f2),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    table = pd.DataFrame(rows)
    eligible = table[table["recall"] >= recall_floor].copy()
    if len(eligible) > 0:
        selected = eligible.sort_values(["f2", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
        selection_rule = f"max_f2_among_thresholds_with_recall_at_least_{recall_floor:.2f}"
    else:
        selected = table.sort_values(["f2", "recall", "precision"], ascending=[False, False, False]).iloc[0]
        selection_rule = f"max_f2_no_threshold_met_recall_floor_{recall_floor:.2f}"

    selected_threshold = float(selected["threshold"])
    selected_metrics = selected.to_dict()
    selected_metrics["threshold_selection_rule"] = selection_rule
    return selected_threshold, selected_metrics, table


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_positive_count": int(y_pred.sum()),
    }


def train_catboost(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
) -> tuple[CatBoostClassifier, np.ndarray, dict[str, Any]]:
    X_train_full = prepare_catboost_frame(train_df, features, categorical_features)
    X_val = prepare_catboost_frame(val_df, features, categorical_features)
    y_train_full = train_df[TARGET_COL].astype(int)
    y_val = val_df[TARGET_COL].astype(int)

    X_train, y_train, sampling_metadata = undersample_training_data(
        X_train_full,
        y_train_full,
        majority_to_minority_ratio=UNDERSAMPLE_MAJORITY_TO_MINORITY_RATIO,
        random_state=RANDOM_STATE,
    )

    cat_feature_indices = [features.index(col) for col in categorical_features if col in features]

    model = CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=RANDOM_STATE,
        class_weights=[1.0, CATBOOST_POSITIVE_CLASS_WEIGHT_AFTER_SAMPLING],
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        X_train,
        y_train,
        cat_features=cat_feature_indices,
        eval_set=(X_val, y_val),
        use_best_model=True,
        early_stopping_rounds=50,
        verbose=False,
    )
    scores = model.predict_proba(X_val)[:, 1]
    return model, scores, sampling_metadata


def train_logistic_regression(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
) -> tuple[Pipeline, np.ndarray, dict[str, Any]]:
    X_train = train_df[features].copy()
    X_val = val_df[features].copy()
    y_train = train_df[TARGET_COL].astype(int)

    numeric_features = [col for col in features if col not in categorical_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_transformer, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_val)[:, 1]
    metadata = {
        "training_negative_count": int((y_train == 0).sum()),
        "training_positive_count": int((y_train == 1).sum()),
        "class_handling": "class_weight_balanced_no_sampling",
    }
    return model, scores, metadata


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    train_path = project_root / "data" / "processed" / "expanded_shared_splits" / "train.csv"
    val_path = project_root / "data" / "processed" / "expanded_shared_splits" / "validation.csv"
    feature_sets_path = project_root / "outputs" / "tables" / "expanded_feature_screening" / "07_feature_set_definitions_for_next_experiment.csv"

    output_dir = project_root / "outputs" / "tables" / "expanded_feature_group_experiments"
    predictions_dir = project_root / "outputs" / "predictions" / "expanded_feature_group_experiments"
    models_dir = project_root / "outputs" / "models" / "expanded_feature_group_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    feature_sets = load_feature_sets(feature_sets_path)

    y_val = val_df[TARGET_COL].astype(int).to_numpy()
    all_result_rows: list[dict[str, Any]] = []
    all_metadata: list[dict[str, Any]] = []

    for feature_set in feature_sets:
        features = validate_feature_set(feature_set, train_df, val_df)
        categorical_features = infer_categorical_features(features)

        print(f"Running feature set: {feature_set.name} ({len(features)} features)")

        model_specs = [
            ("catboost_3to1_under_ratio_weight", train_catboost),
            ("logistic_regression_balanced", train_logistic_regression),
        ]

        for model_name, train_func in model_specs:
            model, scores, training_metadata = train_func(train_df, val_df, features, categorical_features)
            threshold, threshold_metrics, threshold_table = threshold_search(
                y_val,
                scores,
                recall_floor=RECALL_FLOOR_FOR_THRESHOLD_SELECTION,
            )
            eval_metrics = evaluate_scores(y_val, scores, threshold)

            result_row = {
                "feature_set_name": feature_set.name,
                "model_name": model_name,
                "feature_count": len(features),
                "purpose": feature_set.purpose,
                "categorical_features": ";".join(categorical_features),
                **eval_metrics,
                "threshold_selection_rule": threshold_metrics["threshold_selection_rule"],
            }
            all_result_rows.append(result_row)

            prediction_table = pd.DataFrame(
                {
                    SOURCE_ID_COL: val_df[SOURCE_ID_COL] if SOURCE_ID_COL in val_df.columns else np.arange(len(val_df)),
                    TARGET_COL: y_val,
                    "score": scores,
                    "predicted_label": (scores >= threshold).astype(int),
                    "threshold": threshold,
                }
            )
            safe_name = f"{feature_set.name}__{model_name}"
            prediction_table.to_csv(predictions_dir / f"{safe_name}_validation_predictions.csv", index=False)
            threshold_table.to_csv(predictions_dir / f"{safe_name}_threshold_table.csv", index=False)
            joblib.dump(model, models_dir / f"{safe_name}.joblib")

            metadata_row = {
                "feature_set_name": feature_set.name,
                "model_name": model_name,
                "features": features,
                "categorical_features": categorical_features,
                "training_metadata": training_metadata,
            }
            all_metadata.append(metadata_row)

            print(
                f"  {model_name}: PR-AUC={eval_metrics['pr_auc']:.4f}, "
                f"ROC-AUC={eval_metrics['roc_auc']:.4f}, "
                f"threshold={threshold:.2f}, precision={eval_metrics['precision']:.4f}, "
                f"recall={eval_metrics['recall']:.4f}, F1={eval_metrics['f1']:.4f}"
            )

    results = pd.DataFrame(all_result_rows)
    results = results.sort_values(["pr_auc", "f1", "recall", "precision"], ascending=[False, False, False, False])
    results.to_csv(output_dir / "01_validation_results_all.csv", index=False)

    catboost_results = results[results["model_name"] == "catboost_3to1_under_ratio_weight"].copy()
    catboost_results = catboost_results.sort_values(["pr_auc", "f1", "recall", "precision"], ascending=[False, False, False, False])
    catboost_results.to_csv(output_dir / "02_catboost_feature_set_ranking.csv", index=False)

    best_by_feature_set = (
        results.sort_values(["feature_set_name", "pr_auc", "f1"], ascending=[True, False, False])
        .groupby("feature_set_name", as_index=False)
        .head(1)
        .sort_values(["pr_auc", "f1"], ascending=[False, False])
    )
    best_by_feature_set.to_csv(output_dir / "03_best_model_by_feature_set.csv", index=False)

    compact_columns = [
        "feature_set_name",
        "model_name",
        "feature_count",
        "threshold",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "predicted_positive_count",
    ]
    results[compact_columns].to_csv(output_dir / "04_validation_metrics_compact.csv", index=False)

    with open(output_dir / "05_experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_path": str(train_path),
                "validation_path": str(val_path),
                "feature_sets_path": str(feature_sets_path),
                "test_set_used": False,
                "random_state": RANDOM_STATE,
                "catboost_imbalance_method": {
                    "training_only_undersampling_majority_to_minority_ratio": UNDERSAMPLE_MAJORITY_TO_MINORITY_RATIO,
                    "positive_class_weight_after_sampling": CATBOOST_POSITIVE_CLASS_WEIGHT_AFTER_SAMPLING,
                },
                "threshold_selection": {
                    "recall_floor": RECALL_FLOOR_FOR_THRESHOLD_SELECTION,
                    "primary_rule": "maximise F2 among thresholds meeting the recall floor; otherwise maximise F2 overall",
                },
                "model_metadata": all_metadata,
            },
            f,
            indent=2,
        )

    top = results.iloc[0]
    top_cat = catboost_results.iloc[0]
    summary_lines = [
        "Expanded feature-group experiment summary",
        "=========================================",
        "Test set used: No. These are validation-only experiments.",
        f"Feature sets compared: {len(feature_sets)}",
        f"Total model runs: {len(results)}",
        "",
        "Best overall validation run:",
        f"- Feature set: {top['feature_set_name']}",
        f"- Model: {top['model_name']}",
        f"- PR-AUC: {top['pr_auc']:.6f}",
        f"- ROC-AUC: {top['roc_auc']:.6f}",
        f"- Threshold: {top['threshold']:.2f}",
        f"- Precision: {top['precision']:.6f}",
        f"- Recall: {top['recall']:.6f}",
        f"- F1: {top['f1']:.6f}",
        f"- Confusion matrix TN/FP/FN/TP: {int(top['tn'])}/{int(top['fp'])}/{int(top['fn'])}/{int(top['tp'])}",
        "",
        "Best CatBoost validation run:",
        f"- Feature set: {top_cat['feature_set_name']}",
        f"- PR-AUC: {top_cat['pr_auc']:.6f}",
        f"- ROC-AUC: {top_cat['roc_auc']:.6f}",
        f"- Threshold: {top_cat['threshold']:.2f}",
        f"- Precision: {top_cat['precision']:.6f}",
        f"- Recall: {top_cat['recall']:.6f}",
        f"- F1: {top_cat['f1']:.6f}",
        "",
        "Interpretation rule:",
        "This step identifies promising feature sets only. It does not select the final model because the test set is still untouched.",
    ]
    (output_dir / "06_experiment_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("Expanded feature-group experiments complete.")
    print(f"Output folder: {output_dir}")
    print("Top validation runs:")
    print(results[compact_columns].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
