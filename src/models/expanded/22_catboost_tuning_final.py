from pathlib import Path
import json
import warnings
import itertools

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

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "catboost_final_tuning"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "catboost_final_tuning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
FEATURE_SET_NAME = "combined_item_level_no_sums"
RANDOM_STATE = 42
MIN_RECALL_FOR_THRESHOLD = 0.60
MAX_CONFIGS = 60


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


def clean_features(features, train_df, val_df):
    forbidden = {
        "FB1", "FB2", "FB3", "FB4", "FB5", "FB6",
        "bsmas_total", "target_at_risk", "source_row_id",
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

    if "Gender" in features:
        cat_features.append("Gender")
        X_train["Gender"] = X_train["Gender"].astype("string").fillna("missing")
        X_val["Gender"] = X_val["Gender"].astype("string").fillna("missing")

    return X_train, y_train, X_val, y_val, cat_features


def undersample_majority(X, y, ratio):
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


def build_config_list():
    grid = {
        "undersampling_ratio": [2, 3, 5, 7],
        "class_weight_mode": ["ratio_weight", "sqrt_ratio_weight", "no_weight"],
        "iterations": [400, 600, 800],
        "learning_rate": [0.02, 0.03, 0.05],
        "depth": [3, 4, 5, 6],
        "l2_leaf_reg": [3, 5, 7, 10],
        "random_strength": [0.5, 1.0, 2.0],
        "border_count": [64, 128],
    }

    keys = list(grid.keys())
    all_configs = [dict(zip(keys, values)) for values in itertools.product(*[grid[k] for k in keys])]

    rng = np.random.default_rng(RANDOM_STATE)
    selected_idx = rng.choice(len(all_configs), size=min(MAX_CONFIGS, len(all_configs)), replace=False)
    selected_configs = [all_configs[i] for i in selected_idx]

    baseline_config = {
        "undersampling_ratio": 5,
        "class_weight_mode": "ratio_weight",
        "iterations": 500,
        "learning_rate": 0.03,
        "depth": 4,
        "l2_leaf_reg": 5,
        "random_strength": 1.0,
        "border_count": 128,
    }

    selected_configs.insert(0, baseline_config)
    return selected_configs


def class_weights_from_mode(mode, ratio):
    if mode == "ratio_weight":
        return [1.0, float(ratio)]
    if mode == "sqrt_ratio_weight":
        return [1.0, float(np.sqrt(ratio))]
    if mode == "no_weight":
        return None
    raise ValueError(f"Unknown class weight mode: {mode}")


def train_and_evaluate_config(config, X_train, y_train, X_val, y_val, cat_features, run_id):
    ratio = int(config["undersampling_ratio"])
    X_sampled, y_sampled = undersample_majority(X_train, y_train, ratio)

    class_weights = class_weights_from_mode(config["class_weight_mode"], ratio)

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
        od_type="Iter",
        od_wait=75,
    )

    model.fit(
        X_sampled,
        y_sampled,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )

    val_prob = model.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(y_val, val_prob)
    pr_auc = average_precision_score(y_val, val_prob)

    best_threshold, threshold_df, threshold_rule = get_threshold_metrics(
        y_true=y_val,
        y_prob=val_prob,
        min_recall=MIN_RECALL_FOR_THRESHOLD,
    )

    result = {
        "run_id": run_id,
        "feature_set_name": FEATURE_SET_NAME,
        "feature_count": X_train.shape[1],
        "train_rows_before_sampling": int(len(X_train)),
        "train_positive_before_sampling": int(y_train.sum()),
        "train_negative_before_sampling": int((y_train == 0).sum()),
        "train_rows_after_sampling": int(len(X_sampled)),
        "train_positive_after_sampling": int(y_sampled.sum()),
        "train_negative_after_sampling": int((y_sampled == 0).sum()),
        "class_weights": str(class_weights),
        "threshold_selection_rule": threshold_rule,
        "best_iteration": int(model.get_best_iteration() if model.get_best_iteration() is not None else config["iterations"]),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        **best_threshold,
        **config,
    }

    threshold_df.to_csv(
        OUTPUT_DIR / f"threshold_sensitivity_run_{run_id:03d}.csv",
        index=False,
    )

    return result, model


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    feature_sets = load_feature_sets(FEATURE_SET_PATH)

    if FEATURE_SET_NAME not in feature_sets:
        raise ValueError(f"Feature set not found: {FEATURE_SET_NAME}")

    features, missing, forbidden_found = clean_features(
        feature_sets[FEATURE_SET_NAME],
        train_df,
        val_df,
    )

    if missing:
        print(f"Missing features skipped: {missing}")

    if forbidden_found:
        print(f"Forbidden features removed: {forbidden_found}")

    if len(features) == 0:
        raise ValueError("No usable features found.")

    X_train, y_train, X_val, y_val, cat_features = prepare_xy(train_df, val_df, features)

    configs = build_config_list()

    print("CatBoost final tuning started.")
    print(f"Feature set: {FEATURE_SET_NAME}")
    print(f"Feature count: {len(features)}")
    print(f"Train rows: {len(X_train)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Configurations to run: {len(configs)}")
    print("Test set is not loaded or touched.")
    print("")

    results = []
    best_model = None
    best_result = None

    for run_id, config in enumerate(configs, start=1):
        result, model = train_and_evaluate_config(
            config=config,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            cat_features=cat_features,
            run_id=run_id,
        )

        results.append(result)

        if best_result is None:
            best_result = result
            best_model = model
        else:
            current_key = (
                result["pr_auc"],
                result["f1"],
                result["recall"],
                result["precision"],
            )
            best_key = (
                best_result["pr_auc"],
                best_result["f1"],
                best_result["recall"],
                best_result["precision"],
            )

            if current_key > best_key:
                best_result = result
                best_model = model

        print(
            f"Run {run_id:03d}/{len(configs)}: "
            f"PR-AUC={result['pr_auc']:.4f}, "
            f"ROC-AUC={result['roc_auc']:.4f}, "
            f"threshold={result['threshold']:.2f}, "
            f"precision={result['precision']:.4f}, "
            f"recall={result['recall']:.4f}, "
            f"F1={result['f1']:.4f}, "
            f"ratio={result['undersampling_ratio']}, "
            f"weight={result['class_weight_mode']}, "
            f"depth={result['depth']}, "
            f"lr={result['learning_rate']}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["pr_auc", "f1", "recall", "precision"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    all_results_path = OUTPUT_DIR / "01_catboost_tuning_all_results.csv"
    results_df.to_csv(all_results_path, index=False)

    compact_cols = [
        "run_id",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "tn",
        "fp",
        "fn",
        "tp",
        "predicted_positive_count",
        "undersampling_ratio",
        "class_weight_mode",
        "iterations",
        "best_iteration",
        "learning_rate",
        "depth",
        "l2_leaf_reg",
        "random_strength",
        "border_count",
    ]

    compact_path = OUTPUT_DIR / "02_catboost_tuning_compact_ranking.csv"
    results_df[compact_cols].to_csv(compact_path, index=False)

    best_path = OUTPUT_DIR / "03_catboost_tuning_best_config.json"
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(best_result, f, indent=2)

    feature_path = OUTPUT_DIR / "04_catboost_tuning_feature_list.csv"
    pd.DataFrame({"feature_name": features}).to_csv(feature_path, index=False)

    metadata = {
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "feature_set_path": str(FEATURE_SET_PATH),
        "feature_set_name": FEATURE_SET_NAME,
        "target_col": TARGET_COL,
        "random_state": RANDOM_STATE,
        "max_configs": MAX_CONFIGS,
        "min_recall_for_threshold": MIN_RECALL_FOR_THRESHOLD,
        "test_set_used": False,
        "selection_rule": "primary PR-AUC, then F1, then recall, then precision",
    }

    metadata_path = OUTPUT_DIR / "05_catboost_tuning_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    best_model_path = MODEL_DIR / "best_validation_tuned_catboost.cbm"
    best_model.save_model(str(best_model_path))

    summary_path = OUTPUT_DIR / "06_catboost_tuning_summary.txt"
    lines = []
    lines.append("CatBoost final tuning complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append(f"Model folder: {MODEL_DIR}")
    lines.append("")
    lines.append("Top 10 runs:")
    lines.append(results_df[compact_cols].head(10).to_string(index=False))
    lines.append("")
    lines.append("Best config:")
    lines.append(json.dumps(best_result, indent=2))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("")
    print("CatBoost final tuning complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Best model saved to: {best_model_path}")
    print("")
    print("Top 10 runs:")
    print(results_df[compact_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()