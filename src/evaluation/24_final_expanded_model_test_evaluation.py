from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.utils import resample

from catboost import CatBoostClassifier


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "validation.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "test.csv"

FEATURE_SET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "expanded_feature_screening"
    / "07_feature_set_definitions_for_next_experiment.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_expanded_model"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "final_expanded_model"
NOTES_DIR = PROJECT_ROOT / "outputs" / "notes"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
FEATURE_SET_NAME = "combined_item_level_no_sums"
RANDOM_STATE = 42
MIN_RECALL_FOR_THRESHOLD = 0.60


def load_feature_sets(path: Path) -> dict:
    df = pd.read_csv(path)

    if "feature_set_name" not in df.columns:
        raise ValueError(f"feature_set_name not found. Columns: {list(df.columns)}")

    feature_sets = {}

    if "features" in df.columns:
        for _, row in df.iterrows():
            name = str(row["feature_set_name"]).strip()
            raw = row["features"]

            if pd.isna(raw):
                features = []
            else:
                text = str(raw).strip()
                if ";" in text:
                    parts = text.split(";")
                elif "|" in text:
                    parts = text.split("|")
                else:
                    parts = text.split(",")
                features = [p.strip() for p in parts if p.strip()]

            feature_sets[name] = features

        return feature_sets

    possible_cols = ["feature_name", "feature", "column_name", "input_feature", "selected_feature"]

    feature_col = None
    for col in possible_cols:
        if col in df.columns:
            feature_col = col
            break

    if feature_col is None:
        raise ValueError(f"No feature column found. Columns: {list(df.columns)}")

    for name, group in df.groupby("feature_set_name"):
        feature_sets[str(name)] = group[feature_col].dropna().astype(str).tolist()

    return feature_sets


def clean_features(features, train_df, val_df, test_df):
    forbidden = {
        "FB1",
        "FB2",
        "FB3",
        "FB4",
        "FB5",
        "FB6",
        "bsmas_total",
        "target_at_risk",
        "source_row_id",
    }

    cleaned = []

    for col in features:
        if col in forbidden:
            continue
        if col not in train_df.columns:
            continue
        if col not in val_df.columns:
            continue
        if col not in test_df.columns:
            continue
        cleaned.append(col)

    return cleaned


def get_model_configs():
    return {
        "old8_under3_ratio_weight": {
            "feature_mode": "current_8",
            "undersampling_ratio": 3,
            "class_weight_mode": "ratio_weight",
            "iterations": 500,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 5,
            "random_strength": 1.0,
            "border_count": 128,
        },
        "final_tuned_catboost_run22": {
            "feature_mode": "expanded",
            "undersampling_ratio": 5,
            "class_weight_mode": "sqrt_ratio_weight",
            "iterations": 305,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 3,
            "random_strength": 2.0,
            "border_count": 128,
        },
    }


def class_weights_from_mode(mode, ratio):
    if mode == "ratio_weight":
        return [1.0, float(ratio)]
    if mode == "sqrt_ratio_weight":
        return [1.0, float(np.sqrt(ratio))]
    if mode == "no_weight":
        return None
    raise ValueError(f"Unknown class weight mode: {mode}")


def undersample_majority_df(X, y, ratio):
    train = X.copy()
    train[TARGET_COL] = y.values

    pos = train[train[TARGET_COL] == 1]
    neg = train[train[TARGET_COL] == 0]

    n_neg_needed = min(len(neg), len(pos) * ratio)

    neg_sampled = resample(
        neg,
        replace=False,
        n_samples=n_neg_needed,
        random_state=RANDOM_STATE,
    )

    sampled = pd.concat([pos, neg_sampled], axis=0)
    sampled = sampled.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    y_sampled = sampled[TARGET_COL].astype(int)
    X_sampled = sampled.drop(columns=[TARGET_COL])

    return X_sampled, y_sampled


def prepare_xy(train_df, val_df, test_df, features):
    X_train = train_df[features].copy()
    y_train = train_df[TARGET_COL].astype(int).copy()

    X_val = val_df[features].copy()
    y_val = val_df[TARGET_COL].astype(int).copy()

    X_test = test_df[features].copy()
    y_test = test_df[TARGET_COL].astype(int).copy()

    cat_features = []

    if "Gender" in features:
        cat_features.append("Gender")
        X_train["Gender"] = X_train["Gender"].astype("string").fillna("missing")
        X_val["Gender"] = X_val["Gender"].astype("string").fillna("missing")
        X_test["Gender"] = X_test["Gender"].astype("string").fillna("missing")

    return X_train, y_train, X_val, y_val, X_test, y_test, cat_features


def get_threshold_metrics(y_true, y_prob, min_recall=0.60):
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    rows = []

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            zero_division=0,
        )

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "predicted_positive_count": int(y_pred.sum()),
            }
        )

    threshold_df = pd.DataFrame(rows)
    eligible = threshold_df[threshold_df["recall"] >= min_recall].copy()

    if len(eligible) > 0:
        best = eligible.sort_values(
            by=["f1", "precision", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        rule = f"max_f1_with_recall_at_least_{min_recall}"
    else:
        best = threshold_df.sort_values(
            by=["f1", "precision", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        rule = "max_f1_no_min_recall_available"

    return best.to_dict(), threshold_df, rule


def evaluate_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_positive_count": int(y_pred.sum()),
    }

    return metrics, y_pred


def train_model(X_train, y_train, X_val, y_val, cat_features, config):
    ratio = int(config["undersampling_ratio"])

    X_sampled, y_sampled = undersample_majority_df(
        X_train,
        y_train,
        ratio,
    )

    class_weights = class_weights_from_mode(
        config["class_weight_mode"],
        ratio,
    )

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=int(config["iterations"]),
        learning_rate=float(config["learning_rate"]),
        depth=int(config["depth"]),
        l2_leaf_reg=float(config["l2_leaf_reg"]),
        random_strength=float(config["random_strength"]),
        border_count=int(config["border_count"]),
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        class_weights=class_weights,
    )

    model.fit(
        X_sampled,
        y_sampled,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        use_best_model=False,
    )

    training_info = {
        "train_rows_before_sampling": int(len(X_train)),
        "train_positive_before_sampling": int(y_train.sum()),
        "train_negative_before_sampling": int((y_train == 0).sum()),
        "train_rows_after_sampling": int(len(X_sampled)),
        "train_positive_after_sampling": int(y_sampled.sum()),
        "train_negative_after_sampling": int((y_sampled == 0).sum()),
        "class_weights": str(class_weights),
    }

    return model, training_info


def run_model(model_label, config, train_df, val_df, test_df, features):
    X_train, y_train, X_val, y_val, X_test, y_test, cat_features = prepare_xy(
        train_df,
        val_df,
        test_df,
        features,
    )

    model, training_info = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        cat_features,
        config,
    )

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    best_threshold, threshold_df, threshold_rule = get_threshold_metrics(
        y_true=y_val,
        y_prob=val_prob,
        min_recall=MIN_RECALL_FOR_THRESHOLD,
    )

    selected_threshold = float(best_threshold["threshold"])

    val_metrics, val_pred = evaluate_at_threshold(
        y_true=y_val,
        y_prob=val_prob,
        threshold=selected_threshold,
    )

    test_metrics, test_pred = evaluate_at_threshold(
        y_true=y_test,
        y_prob=test_prob,
        threshold=selected_threshold,
    )

    model_path = MODEL_DIR / f"{model_label}.cbm"
    model.save_model(str(model_path))

    threshold_df.to_csv(
        OUTPUT_DIR / f"threshold_sensitivity_validation__{model_label}.csv",
        index=False,
    )

    pd.DataFrame({"feature_name": features}).to_csv(
        OUTPUT_DIR / f"feature_list__{model_label}.csv",
        index=False,
    )

    val_predictions = val_df.copy()
    val_predictions["model_probability"] = val_prob
    val_predictions["selected_threshold"] = selected_threshold
    val_predictions["model_prediction"] = val_pred

    test_predictions = test_df.copy()
    test_predictions["model_probability"] = test_prob
    test_predictions["selected_threshold"] = selected_threshold
    test_predictions["model_prediction"] = test_pred

    val_predictions.to_csv(
        OUTPUT_DIR / f"validation_predictions__{model_label}.csv",
        index=False,
    )

    test_predictions.to_csv(
        OUTPUT_DIR / f"test_predictions__{model_label}.csv",
        index=False,
    )

    rows = []

    for split_name, metrics in [("validation", val_metrics), ("test", test_metrics)]:
        row = {
            "model_label": model_label,
            "split": split_name,
            "feature_mode": config["feature_mode"],
            "feature_count": len(features),
            "undersampling_ratio": config["undersampling_ratio"],
            "class_weight_mode": config["class_weight_mode"],
            "iterations": config["iterations"],
            "learning_rate": config["learning_rate"],
            "depth": config["depth"],
            "l2_leaf_reg": config["l2_leaf_reg"],
            "random_strength": config["random_strength"],
            "border_count": config["border_count"],
            "threshold_selection_rule": threshold_rule,
            "selected_threshold": selected_threshold,
            "model_path": str(model_path),
            **training_info,
            **metrics,
        }
        rows.append(row)

    return rows


def write_decision_note():
    path = NOTES_DIR / "final_model_selection_decision.md"

    text = """# Final Model Selection Decision

## Selected model

The selected model before final test evaluation is tuned CatBoost Run 22.

## Selected configuration

Feature set: combined_item_level_no_sums
Feature count: 38
Model family: CatBoost
Undersampling ratio: 5:1
Class weight mode: sqrt_ratio_weight
Iterations: 305
Learning rate: 0.03
Depth: 4
L2 leaf reg: 3
Random strength: 2.0
Border count: 128

## Selection justification

CatBoost was selected because it ranked highest by mean PR-AUC in the repeated cross-validation comparison of the original project model families. TabM was close, but CatBoost gave stronger PR-AUC and better interpretability for the next explainability stage.

The tuned CatBoost Run 22 configuration was selected because it ranked highest in the CatBoost-only repeated CV confirmation after tuning. It also produced better PR-AUC, precision, F1 and lower false-positive burden than the old 8-feature CatBoost baseline.

Supplementary imbalance-specific methods were tested after installing imbalanced-learn. BalancedRandomForest, EasyEnsemble, SMOTE Logistic Regression and SMOTE Random Forest did not outperform the selected tuned CatBoost model in repeated CV.

## Test-set rule

The test set was not used for model selection. It is used only once after the final model decision is frozen.
"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    return path


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_sets = load_feature_sets(FEATURE_SET_PATH)

    if FEATURE_SET_NAME not in feature_sets:
        raise ValueError(f"Feature set not found: {FEATURE_SET_NAME}")

    expanded_features = clean_features(
        feature_sets[FEATURE_SET_NAME],
        train_df,
        val_df,
        test_df,
    )

    current_8_features = [
        "C37_weekday_sum",
        "C37_weekend_sum",
        "Weekly_SNS_time2",
        "SNS_use",
        "Age",
        "Gender",
        "RSES_sum",
        "CESD_sum",
    ]

    configs = get_model_configs()

    model_runs = [
        ("old8_under3_ratio_weight", configs["old8_under3_ratio_weight"], current_8_features),
        ("final_tuned_catboost_run22", configs["final_tuned_catboost_run22"], expanded_features),
    ]

    print("Final untouched test evaluation started.")
    print(f"Train rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"Expanded feature count: {len(expanded_features)}")
    print("Final selected model before test: final_tuned_catboost_run22")
    print("")

    all_rows = []

    for model_label, config, features in model_runs:
        print(f"Running model: {model_label}")

        rows = run_model(
            model_label=model_label,
            config=config,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            features=features,
        )

        all_rows.extend(rows)

        for row in rows:
            print(
                f"  {row['split']}: "
                f"threshold={row['selected_threshold']:.2f}, "
                f"accuracy={row['accuracy']:.4f}, "
                f"PR-AUC={row['pr_auc']:.4f}, "
                f"ROC-AUC={row['roc_auc']:.4f}, "
                f"precision={row['precision']:.4f}, "
                f"recall={row['recall']:.4f}, "
                f"F1={row['f1']:.4f}, "
                f"TN={row['tn']}, "
                f"FP={row['fp']}, "
                f"FN={row['fn']}, "
                f"TP={row['tp']}"
            )

        print("")

    results_df = pd.DataFrame(all_rows)

    full_path = OUTPUT_DIR / "01_final_validation_and_test_metrics.csv"
    results_df.to_csv(full_path, index=False)

    compact_cols = [
        "model_label",
        "split",
        "feature_mode",
        "feature_count",
        "selected_threshold",
        "accuracy",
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
        "undersampling_ratio",
        "class_weight_mode",
        "iterations",
        "learning_rate",
        "depth",
        "l2_leaf_reg",
        "random_strength",
        "border_count",
    ]

    compact_path = OUTPUT_DIR / "02_final_model_comparison_compact.csv"
    results_df[compact_cols].to_csv(compact_path, index=False)

    test_only_path = OUTPUT_DIR / "03_final_test_metrics_only.csv"
    results_df[results_df["split"] == "test"].to_csv(test_only_path, index=False)

    metadata = {
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "test_path": str(TEST_PATH),
        "feature_set_path": str(FEATURE_SET_PATH),
        "final_selected_model_before_test": "final_tuned_catboost_run22",
        "target_col": TARGET_COL,
        "random_state": RANDOM_STATE,
        "min_recall_for_threshold": MIN_RECALL_FOR_THRESHOLD,
        "test_set_role": "Final untouched evaluation only",
    }

    metadata_path = OUTPUT_DIR / "04_final_test_evaluation_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    decision_note_path = write_decision_note()

    summary_path = OUTPUT_DIR / "05_final_test_evaluation_summary.txt"
    lines = []
    lines.append("Final untouched test evaluation complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append(f"Decision note: {decision_note_path}")
    lines.append("")
    lines.append("Compact comparison:")
    lines.append(results_df[compact_cols].to_string(index=False))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Final untouched test evaluation complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Decision note: {decision_note_path}")
    print("")
    print("Compact comparison:")
    print(results_df[compact_cols].to_string(index=False))


if __name__ == "__main__":
    main()