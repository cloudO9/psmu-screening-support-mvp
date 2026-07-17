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
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.utils import resample

from catboost import CatBoostClassifier


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "validation.csv"

FEATURE_SET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "expanded_feature_screening"
    / "07_feature_set_definitions_for_next_experiment.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "repeated_cv_final_candidates"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
SOURCE_ID_COL = "source_row_id"
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3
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

            feature_sets[name] = features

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
            feature_sets[str(name)] = group[feature_col].dropna().astype(str).tolist()
        return feature_sets

    raise ValueError(
        "Could not read feature-set definitions. "
        f"Found columns: {list(df.columns)}"
    )


def clean_features(features, df):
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

        if col not in df.columns:
            missing.append(col)
            continue

        cleaned.append(col)

    return cleaned, missing, forbidden_found


def prepare_fold_data(train_fold_df, val_fold_df, features):
    X_train = train_fold_df[features].copy()
    y_train = train_fold_df[TARGET_COL].astype(int).copy()

    X_val = val_fold_df[features].copy()
    y_val = val_fold_df[TARGET_COL].astype(int).copy()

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


def apply_imbalance_strategy(X_train, y_train, strategy_name):
    original_pos = int(y_train.sum())
    original_neg = int((y_train == 0).sum())

    if original_pos == 0:
        raise ValueError("Fold training data contains zero positive cases.")

    original_ratio_weight = original_neg / original_pos

    if strategy_name == "original_ratio_weight":
        return X_train, y_train, [1.0, float(original_ratio_weight)]

    if strategy_name == "under_2to1_ratio_weight":
        X_sampled, y_sampled = undersample_majority(X_train, y_train, 2)
        return X_sampled, y_sampled, [1.0, 2.0]

    if strategy_name == "under_3to1_ratio_weight":
        X_sampled, y_sampled = undersample_majority(X_train, y_train, 3)
        return X_sampled, y_sampled, [1.0, 3.0]

    if strategy_name == "under_5to1_ratio_weight":
        X_sampled, y_sampled = undersample_majority(X_train, y_train, 5)
        return X_sampled, y_sampled, [1.0, 5.0]

    if strategy_name == "over_to_3to1_no_weight":
        X_sampled, y_sampled = oversample_minority_to_ratio(X_train, y_train, 3)
        return X_sampled, y_sampled, None

    raise ValueError(f"Unknown imbalance strategy: {strategy_name}")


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

    return best.to_dict(), selection_rule


def train_and_predict(X_train, y_train, X_val, y_val, cat_features, class_weights):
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

    return model.predict_proba(X_val)[:, 1]


def evaluate_candidate(candidate, df, feature_sets):
    feature_set_name = candidate["feature_set_name"]
    strategy_name = candidate["imbalance_strategy"]

    if feature_set_name not in feature_sets:
        raise ValueError(f"Feature set not found: {feature_set_name}")

    features, missing, forbidden_found = clean_features(feature_sets[feature_set_name], df)

    if len(features) == 0:
        raise ValueError(f"No usable features for feature set: {feature_set_name}")

    if missing:
        print(f"Missing features skipped for {feature_set_name}: {missing}")

    if forbidden_found:
        print(f"Forbidden features removed for {feature_set_name}: {forbidden_found}")

    X_all = df[features].copy()
    y_all = df[TARGET_COL].astype(int).copy()

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )

    fold_rows = []
    fold_number = 0

    for train_idx, val_idx in cv.split(X_all, y_all):
        fold_number += 1

        train_fold_df = df.iloc[train_idx].copy()
        val_fold_df = df.iloc[val_idx].copy()

        X_train, y_train, X_val, y_val, cat_features = prepare_fold_data(
            train_fold_df,
            val_fold_df,
            features,
        )

        X_train_final, y_train_final, class_weights = apply_imbalance_strategy(
            X_train,
            y_train,
            strategy_name,
        )

        y_prob = train_and_predict(
            X_train_final,
            y_train_final,
            X_val,
            y_val,
            cat_features,
            class_weights,
        )

        roc_auc = roc_auc_score(y_val, y_prob)
        pr_auc = average_precision_score(y_val, y_prob)

        best_threshold, selection_rule = get_threshold_metrics(
            y_true=y_val,
            y_prob=y_prob,
            min_recall=MIN_RECALL_FOR_THRESHOLD,
        )

        row = {
            "candidate_name": candidate["candidate_name"],
            "feature_set_name": feature_set_name,
            "imbalance_strategy": strategy_name,
            "fold_number": fold_number,
            "feature_count": len(features),
            "fold_train_rows_before_sampling": int(len(X_train)),
            "fold_train_rows_after_sampling": int(len(X_train_final)),
            "fold_train_positive_before_sampling": int(y_train.sum()),
            "fold_train_negative_before_sampling": int((y_train == 0).sum()),
            "fold_train_positive_after_sampling": int(y_train_final.sum()),
            "fold_train_negative_after_sampling": int((y_train_final == 0).sum()),
            "fold_validation_rows": int(len(X_val)),
            "fold_validation_positive": int(y_val.sum()),
            "fold_validation_negative": int((y_val == 0).sum()),
            "class_weights": str(class_weights),
            "threshold_selection_rule": selection_rule,
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            **best_threshold,
        }

        fold_rows.append(row)

        print(
            f"    Fold {fold_number:02d}: "
            f"PR-AUC={pr_auc:.4f}, "
            f"ROC-AUC={roc_auc:.4f}, "
            f"precision={best_threshold['precision']:.4f}, "
            f"recall={best_threshold['recall']:.4f}, "
            f"F1={best_threshold['f1']:.4f}"
        )

    return pd.DataFrame(fold_rows)


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Train split not found: {TRAIN_PATH}")

    if not VAL_PATH.exists():
        raise FileNotFoundError(f"Validation split not found: {VAL_PATH}")

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    df = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column not found: {TARGET_COL}")

    feature_sets = load_feature_sets(FEATURE_SET_PATH)

    candidates = [
        {
            "candidate_name": "current8_under3to1",
            "feature_set_name": "current_8_baseline",
            "imbalance_strategy": "under_3to1_ratio_weight",
        },
        {
            "candidate_name": "itemlevel_under2to1",
            "feature_set_name": "combined_item_level_no_sums",
            "imbalance_strategy": "under_2to1_ratio_weight",
        },
        {
            "candidate_name": "itemlevel_under3to1",
            "feature_set_name": "combined_item_level_no_sums",
            "imbalance_strategy": "under_3to1_ratio_weight",
        },
        {
            "candidate_name": "itemlevel_under5to1",
            "feature_set_name": "combined_item_level_no_sums",
            "imbalance_strategy": "under_5to1_ratio_weight",
        },
        {
            "candidate_name": "itemlevel_over3to1",
            "feature_set_name": "combined_item_level_no_sums",
            "imbalance_strategy": "over_to_3to1_no_weight",
        },
        {
            "candidate_name": "itemlevel_original_weight",
            "feature_set_name": "combined_item_level_no_sums",
            "imbalance_strategy": "original_ratio_weight",
        },
        {
            "candidate_name": "sums_noitems_over3to1",
            "feature_set_name": "combined_expanded_sums_no_items",
            "imbalance_strategy": "over_to_3to1_no_weight",
        },
    ]

    print("Repeated cross-validation started.")
    print(f"Train plus validation rows: {len(df)}")
    print(f"Positive cases: {int(df[TARGET_COL].sum())}")
    print(f"Negative cases: {int((df[TARGET_COL] == 0).sum())}")
    print(f"Folds: {N_SPLITS}")
    print(f"Repeats: {N_REPEATS}")
    print("Test set is not loaded or touched.")
    print("")

    all_fold_results = []

    for candidate in candidates:
        print(f"Running candidate: {candidate['candidate_name']}")
        fold_df = evaluate_candidate(candidate, df, feature_sets)
        all_fold_results.append(fold_df)
        print("")

    fold_results_df = pd.concat(all_fold_results, axis=0).reset_index(drop=True)

    fold_results_path = OUTPUT_DIR / "01_repeated_cv_fold_results.csv"
    fold_results_df.to_csv(fold_results_path, index=False)

    metric_cols = [
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "fp",
        "fn",
        "tp",
        "tn",
        "predicted_positive_count",
    ]

    summary_rows = []

    for candidate_name, group in fold_results_df.groupby("candidate_name"):
        row = {
            "candidate_name": candidate_name,
            "feature_set_name": group["feature_set_name"].iloc[0],
            "imbalance_strategy": group["imbalance_strategy"].iloc[0],
            "feature_count": int(group["feature_count"].iloc[0]),
            "fold_count": int(len(group)),
        }

        for col in metric_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_std"] = float(group[col].std(ddof=1))
            row[f"{col}_min"] = float(group[col].min())
            row[f"{col}_max"] = float(group[col].max())

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        by=["pr_auc_mean", "f1_mean", "recall_mean", "precision_mean"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    summary_path = OUTPUT_DIR / "02_repeated_cv_candidate_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    compact_cols = [
        "candidate_name",
        "feature_set_name",
        "imbalance_strategy",
        "feature_count",
        "fold_count",
        "pr_auc_mean",
        "pr_auc_std",
        "roc_auc_mean",
        "roc_auc_std",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "fp_mean",
        "fn_mean",
        "tp_mean",
        "threshold_mean",
    ]

    compact_path = OUTPUT_DIR / "03_repeated_cv_compact_ranking.csv"
    summary_df[compact_cols].to_csv(compact_path, index=False)

    metadata = {
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "feature_set_path": str(FEATURE_SET_PATH),
        "target_col": TARGET_COL,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "min_recall_for_threshold": MIN_RECALL_FOR_THRESHOLD,
        "test_set_used": False,
        "candidates": candidates,
    }

    metadata_path = OUTPUT_DIR / "04_repeated_cv_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary_txt_path = OUTPUT_DIR / "05_repeated_cv_summary.txt"
    lines = []
    lines.append("Repeated cross-validation complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append("")
    lines.append("Files written:")
    lines.append(f"1. {fold_results_path}")
    lines.append(f"2. {summary_path}")
    lines.append(f"3. {compact_path}")
    lines.append(f"4. {metadata_path}")
    lines.append("")
    lines.append("Compact ranking:")
    lines.append(summary_df[compact_cols].to_string(index=False))

    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Repeated cross-validation complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("")
    print("Compact ranking:")
    print(summary_df[compact_cols].to_string(index=False))


if __name__ == "__main__":
    main()