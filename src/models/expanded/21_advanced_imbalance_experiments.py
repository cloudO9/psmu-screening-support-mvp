from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.utils import resample

from catboost import CatBoostClassifier


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "validation.csv"

FEATURE_SET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "expanded_feature_screening"
    / "07_feature_set_definitions_for_next_experiment.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "advanced_imbalance_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
SOURCE_ID_COL = "source_row_id"
RANDOM_STATE = 42
MIN_RECALL_FOR_THRESHOLD = 0.60


def load_feature_sets(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Feature-set definition file not found: {path}")

    df = pd.read_csv(path)

    if "feature_set_name" not in df.columns:
        raise ValueError(
            "Feature-set file must contain 'feature_set_name'. "
            f"Found columns: {list(df.columns)}"
        )

    feature_sets = {}

    if "features" in df.columns:
        for _, row in df.iterrows():
            name = str(row["feature_set_name"]).strip()

            purpose = ""
            if "purpose" in df.columns and not pd.isna(row.get("purpose", np.nan)):
                purpose = str(row["purpose"])

            raw_features = row["features"]
            if pd.isna(raw_features):
                features = []
            else:
                text = str(raw_features).strip()

                if ";" in text:
                    parts = text.split(";")
                elif "|" in text:
                    parts = text.split("|")
                else:
                    parts = text.split(",")

                features = [p.strip() for p in parts if p.strip()]

            feature_sets[name] = {
                "name": name,
                "purpose": purpose,
                "features": features,
            }

        return feature_sets

    possible_feature_cols = [
        "feature_name",
        "feature",
        "column_name",
        "input_feature",
        "selected_feature",
    ]

    feature_col = None
    for col in possible_feature_cols:
        if col in df.columns:
            feature_col = col
            break

    if feature_col is not None:
        for name, group in df.groupby("feature_set_name"):
            features = group[feature_col].dropna().astype(str).tolist()
            feature_sets[str(name)] = {
                "name": str(name),
                "purpose": "",
                "features": features,
            }
        return feature_sets

    raise ValueError(
        "Could not read feature-set definitions. "
        "Expected either a 'features' column or a feature-name column. "
        f"Found columns: {list(df.columns)}"
    )


def clean_features(features, train_df, val_df):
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
    missing = []
    forbidden_found = []

    for col in features:
        if col in forbidden:
            forbidden_found.append(col)
            continue

        if col not in train_df.columns or col not in val_df.columns:
            missing.append(col)
            continue

        cleaned.append(col)

    return cleaned, missing, forbidden_found


def prepare_xy(train_df, val_df, features):
    X_train = train_df[features].copy()
    y_train = train_df[TARGET_COL].astype(int).copy()

    X_val = val_df[features].copy()
    y_val = val_df[TARGET_COL].astype(int).copy()

    cat_features = []

    for col in features:
        if col == "Gender":
            cat_features.append(col)
            X_train[col] = X_train[col].astype("string").fillna("missing")
            X_val[col] = X_val[col].astype("string").fillna("missing")

    return X_train, y_train, X_val, y_val, cat_features


def undersample_majority(X, y, majority_to_minority_ratio: int):
    train = X.copy()
    train[TARGET_COL] = y.values

    pos = train[train[TARGET_COL] == 1]
    neg = train[train[TARGET_COL] == 0]

    n_pos = len(pos)
    n_neg_needed = min(len(neg), n_pos * majority_to_minority_ratio)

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


def oversample_minority_to_ratio(X, y, majority_to_minority_ratio: int):
    train = X.copy()
    train[TARGET_COL] = y.values

    pos = train[train[TARGET_COL] == 1]
    neg = train[train[TARGET_COL] == 0]

    target_pos = int(np.ceil(len(neg) / majority_to_minority_ratio))
    target_pos = max(target_pos, len(pos))

    pos_oversampled = resample(
        pos,
        replace=True,
        n_samples=target_pos,
        random_state=RANDOM_STATE,
    )

    sampled = pd.concat([neg, pos_oversampled], axis=0)
    sampled = sampled.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    y_sampled = sampled[TARGET_COL].astype(int)
    X_sampled = sampled.drop(columns=[TARGET_COL])

    return X_sampled, y_sampled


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
        selection_rule = f"max_f1_with_recall_at_least_{min_recall}"
    else:
        best = threshold_df.sort_values(
            by=["f1", "precision", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        selection_rule = "max_f1_no_min_recall_available"

    return best.to_dict(), threshold_df, selection_rule


def train_catboost(X_train, y_train, X_val, y_val, cat_features, class_weights=None):
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=500,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=5,
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        class_weights=class_weights,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        use_best_model=False,
    )

    val_prob = model.predict_proba(X_val)[:, 1]
    return model, val_prob


def evaluate_run(
    feature_set_name,
    model_name,
    features,
    X_train,
    y_train,
    X_val,
    y_val,
    cat_features,
    class_weights,
):
    _, val_prob = train_catboost(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cat_features=cat_features,
        class_weights=class_weights,
    )

    roc_auc = roc_auc_score(y_val, val_prob)
    pr_auc = average_precision_score(y_val, val_prob)

    best_threshold, threshold_df, selection_rule = get_threshold_metrics(
        y_true=y_val,
        y_prob=val_prob,
        min_recall=MIN_RECALL_FOR_THRESHOLD,
    )

    result = {
        "feature_set_name": feature_set_name,
        "model_name": model_name,
        "feature_count": len(features),
        "train_rows": int(len(X_train)),
        "train_positive": int(y_train.sum()),
        "train_negative": int((y_train == 0).sum()),
        "class_weights": str(class_weights),
        "threshold_selection_rule": selection_rule,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        **best_threshold,
    }

    return result, threshold_df


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Train split not found: {TRAIN_PATH}")

    if not VAL_PATH.exists():
        raise FileNotFoundError(f"Validation split not found: {VAL_PATH}")

    if not FEATURE_SET_PATH.exists():
        raise FileNotFoundError(f"Feature-set definition file not found: {FEATURE_SET_PATH}")

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    if TARGET_COL not in train_df.columns or TARGET_COL not in val_df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in train or validation split.")

    feature_sets = load_feature_sets(FEATURE_SET_PATH)

    selected_feature_sets = [
        "current_8_baseline",
        "combined_item_level_no_sums",
        "combined_expanded_sums_no_items",
    ]

    experiments = []

    print("Advanced imbalance experiments started.")
    print(f"Train path: {TRAIN_PATH}")
    print(f"Validation path: {VAL_PATH}")
    print(f"Feature-set path: {FEATURE_SET_PATH}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("Test set is not loaded or touched.")
    print("")

    for feature_set_name in selected_feature_sets:
        if feature_set_name not in feature_sets:
            print(f"Skipping missing feature set: {feature_set_name}")
            continue

        raw_features = feature_sets[feature_set_name]["features"]
        features, missing, forbidden_found = clean_features(raw_features, train_df, val_df)

        if forbidden_found:
            print(f"Forbidden features removed from {feature_set_name}: {forbidden_found}")

        if missing:
            print(f"Missing features skipped from {feature_set_name}: {missing}")

        if len(features) == 0:
            print(f"Skipping {feature_set_name}: no usable features.")
            continue

        X_train_base, y_train_base, X_val, y_val, cat_features = prepare_xy(
            train_df=train_df,
            val_df=val_df,
            features=features,
        )

        print(f"Running feature set: {feature_set_name} ({len(features)} features)")

        original_pos = int(y_train_base.sum())
        original_neg = int((y_train_base == 0).sum())

        if original_pos == 0:
            raise ValueError("Training split has zero positive cases. Cannot run imbalance experiments.")

        original_ratio_weight = original_neg / original_pos

        run_configs = []

        run_configs.append(
            {
                "model_name": "catboost_original_ratio_weight",
                "X_train": X_train_base,
                "y_train": y_train_base,
                "class_weights": [1.0, float(original_ratio_weight)],
            }
        )

        for ratio in [2, 3, 5]:
            X_under, y_under = undersample_majority(
                X_train_base,
                y_train_base,
                majority_to_minority_ratio=ratio,
            )

            run_configs.append(
                {
                    "model_name": f"catboost_under_{ratio}to1_ratio_weight",
                    "X_train": X_under,
                    "y_train": y_under,
                    "class_weights": [1.0, float(ratio)],
                }
            )

        X_over, y_over = oversample_minority_to_ratio(
            X_train_base,
            y_train_base,
            majority_to_minority_ratio=3,
        )

        run_configs.append(
            {
                "model_name": "catboost_over_to_3to1_no_weight",
                "X_train": X_over,
                "y_train": y_over,
                "class_weights": None,
            }
        )

        for config in run_configs:
            result, threshold_df = evaluate_run(
                feature_set_name=feature_set_name,
                model_name=config["model_name"],
                features=features,
                X_train=config["X_train"],
                y_train=config["y_train"],
                X_val=X_val,
                y_val=y_val,
                cat_features=cat_features,
                class_weights=config["class_weights"],
            )

            experiments.append(result)

            threshold_file = OUTPUT_DIR / (
                f"thresholds__{feature_set_name}__{config['model_name']}.csv"
            )
            threshold_df.to_csv(threshold_file, index=False)

            print(
                f"  {config['model_name']}: "
                f"PR-AUC={result['pr_auc']:.4f}, "
                f"ROC-AUC={result['roc_auc']:.4f}, "
                f"threshold={result['threshold']:.2f}, "
                f"precision={result['precision']:.4f}, "
                f"recall={result['recall']:.4f}, "
                f"F1={result['f1']:.4f}, "
                f"FP={int(result['fp'])}, "
                f"FN={int(result['fn'])}, "
                f"TP={int(result['tp'])}"
            )

        print("")

    if len(experiments) == 0:
        raise RuntimeError("No experiments were run. Check feature-set names and input files.")

    results_df = pd.DataFrame(experiments)

    results_df = results_df.sort_values(
        by=["pr_auc", "f1", "recall", "precision"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    all_results_path = OUTPUT_DIR / "01_advanced_imbalance_results_all.csv"
    results_df.to_csv(all_results_path, index=False)

    compact_cols = [
        "feature_set_name",
        "model_name",
        "feature_count",
        "train_rows",
        "train_positive",
        "train_negative",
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

    compact_path = OUTPUT_DIR / "02_advanced_imbalance_metrics_compact.csv"
    results_df[compact_cols].to_csv(compact_path, index=False)

    best_by_feature_set = (
        results_df.sort_values(
            by=["feature_set_name", "pr_auc", "f1", "recall", "precision"],
            ascending=[True, False, False, False, False],
        )
        .groupby("feature_set_name", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    best_by_feature_path = OUTPUT_DIR / "03_best_imbalance_model_by_feature_set.csv"
    best_by_feature_set.to_csv(best_by_feature_path, index=False)

    metadata = {
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "feature_set_path": str(FEATURE_SET_PATH),
        "selected_feature_sets": selected_feature_sets,
        "target_col": TARGET_COL,
        "source_id_col": SOURCE_ID_COL,
        "random_state": RANDOM_STATE,
        "min_recall_for_threshold_selection": MIN_RECALL_FOR_THRESHOLD,
        "test_set_used": False,
        "notes": [
            "Advanced imbalance experiments use train and validation only.",
            "The test split is not loaded or touched in this script.",
            "Thresholds are selected on validation using max F1 subject to recall >= 0.60.",
            "Final model should not be selected until repeated CV and final untouched test evaluation are completed.",
        ],
    }

    metadata_path = OUTPUT_DIR / "04_advanced_imbalance_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary_lines = []
    summary_lines.append("Advanced imbalance experiments complete.")
    summary_lines.append(f"Output folder: {OUTPUT_DIR}")
    summary_lines.append("")
    summary_lines.append("Files written:")
    summary_lines.append(f"1. {all_results_path}")
    summary_lines.append(f"2. {compact_path}")
    summary_lines.append(f"3. {best_by_feature_path}")
    summary_lines.append(f"4. {metadata_path}")
    summary_lines.append("")
    summary_lines.append("Top validation runs:")
    summary_lines.append(results_df[compact_cols].head(10).to_string(index=False))

    summary_path = OUTPUT_DIR / "05_advanced_imbalance_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("Advanced imbalance experiments complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("")
    print("Top validation runs:")
    print(results_df[compact_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()