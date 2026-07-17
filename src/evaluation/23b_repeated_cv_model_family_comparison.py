from pathlib import Path
import json
import warnings
import copy
import random

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

from catboost import CatBoostClassifier


warnings.filterwarnings("ignore")


try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


try:
    import torch
    from torch import nn
    from torch.optim import AdamW
    from tabm import TabM
    TABM_AVAILABLE = True
except Exception:
    TABM_AVAILABLE = False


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

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "repeated_cv_original_model_family_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3
MIN_RECALL_FOR_THRESHOLD = 0.60
FEATURE_SET_NAME = "combined_item_level_no_sums"
UNDER_RATIO = 5


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    if TABM_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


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


def clean_features(features, df):
    forbidden = {
        "FB1", "FB2", "FB3", "FB4", "FB5", "FB6",
        "bsmas_total", "target_at_risk", "source_row_id",
    }

    cleaned = []

    for col in features:
        if col in forbidden:
            continue
        if col not in df.columns:
            continue
        cleaned.append(col)

    return cleaned


def split_feature_types(features):
    categorical_features = []
    numeric_features = []

    for col in features:
        if col == "Gender":
            categorical_features.append(col)
        else:
            numeric_features.append(col)

    return numeric_features, categorical_features


def undersample_majority_df(df, ratio):
    pos = df[df[TARGET_COL] == 1]
    neg = df[df[TARGET_COL] == 0]

    n_neg_needed = min(len(neg), len(pos) * ratio)

    neg_sampled = resample(
        neg,
        replace=False,
        n_samples=n_neg_needed,
        random_state=RANDOM_STATE,
    )

    sampled = pd.concat([pos, neg_sampled], axis=0)
    sampled = sampled.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    return sampled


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

    return best.to_dict(), rule


def build_preprocessor(features, scale_numeric=False):
    numeric_features, categorical_features = split_feature_types(features)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(numeric_steps)

    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []

    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers)


def train_predict_catboost(train_df, val_df, features):
    sampled = undersample_majority_df(train_df, UNDER_RATIO)

    X_train = sampled[features].copy()
    y_train = sampled[TARGET_COL].astype(int).copy()
    X_val = val_df[features].copy()

    cat_features = []

    if "Gender" in features:
        cat_features.append("Gender")
        X_train["Gender"] = X_train["Gender"].astype("string").fillna("missing")
        X_val["Gender"] = X_val["Gender"].astype("string").fillna("missing")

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
        class_weights=[1.0, float(UNDER_RATIO)],
    )

    model.fit(X_train, y_train, cat_features=cat_features)
    return model.predict_proba(X_val)[:, 1]


def train_predict_logistic(train_df, val_df, features):
    X_train = train_df[features].copy()
    y_train = train_df[TARGET_COL].astype(int).copy()
    X_val = val_df[features].copy()

    model = Pipeline(
        [
            ("preprocess", build_preprocessor(features, scale_numeric=True)),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1]


def train_predict_random_forest(train_df, val_df, features):
    sampled = undersample_majority_df(train_df, UNDER_RATIO)

    X_train = sampled[features].copy()
    y_train = sampled[TARGET_COL].astype(int).copy()
    X_val = val_df[features].copy()

    model = Pipeline(
        [
            ("preprocess", build_preprocessor(features, scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=6,
                    min_samples_leaf=5,
                    class_weight={0: 1.0, 1: float(UNDER_RATIO)},
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1]


def train_predict_xgboost(train_df, val_df, features):
    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost is not installed")

    sampled = undersample_majority_df(train_df, UNDER_RATIO)

    X_train = sampled[features].copy()
    y_train = sampled[TARGET_COL].astype(int).copy()
    X_val = val_df[features].copy()

    model = Pipeline(
        [
            ("preprocess", build_preprocessor(features, scale_numeric=False)),
            (
                "model",
                XGBClassifier(
                    n_estimators=500,
                    learning_rate=0.03,
                    max_depth=4,
                    min_child_weight=5,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=5,
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    scale_pos_weight=float(UNDER_RATIO),
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1]


def train_predict_tabm(train_df, val_df, features):
    if not TABM_AVAILABLE:
        raise ImportError("tabm, torch, or required TabM dependency is not installed")

    set_seed(RANDOM_STATE)

    numeric_cols, categorical_cols = split_feature_types(features)

    numeric_imputer = SimpleImputer(strategy="median")

    if numeric_cols:
        X_train_num = numeric_imputer.fit_transform(train_df[numeric_cols])
        X_val_num = numeric_imputer.transform(val_df[numeric_cols])
    else:
        X_train_num = np.zeros((len(train_df), 0), dtype=np.float32)
        X_val_num = np.zeros((len(val_df), 0), dtype=np.float32)

    if "Gender" in categorical_cols:
        train_gender = train_df["Gender"].astype(str).fillna("missing")
        val_gender = val_df["Gender"].astype(str).fillna("missing")
        train_categories = sorted(train_gender.unique())
        gender_mapping = {cat: idx for idx, cat in enumerate(train_categories)}

        X_train_cat = train_gender.map(lambda x: gender_mapping.get(x, 0)).astype(int).to_numpy().reshape(-1, 1)
        X_val_cat = val_gender.map(lambda x: gender_mapping.get(x, 0)).astype(int).to_numpy().reshape(-1, 1)
        cat_cardinalities = [len(gender_mapping)]
    else:
        X_train_cat = np.zeros((len(train_df), 0), dtype=np.int64)
        X_val_cat = np.zeros((len(val_df), 0), dtype=np.int64)
        cat_cardinalities = []

    y_train = train_df[TARGET_COL].astype(np.float32).to_numpy()
    y_val = val_df[TARGET_COL].astype(np.float32).to_numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_num_t = torch.tensor(X_train_num, dtype=torch.float32, device=device)
    X_val_num_t = torch.tensor(X_val_num, dtype=torch.float32, device=device)

    X_train_cat_t = torch.tensor(X_train_cat, dtype=torch.long, device=device)
    X_val_cat_t = torch.tensor(X_val_cat, dtype=torch.long, device=device)

    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)

    model = TabM.make(
        n_num_features=X_train_num.shape[1],
        cat_cardinalities=cat_cardinalities,
        d_out=1,
        k=32,
    ).to(device)

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    pos_weight_value = negative_count / positive_count
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_val_auc = -1.0
    best_state = None
    patience = 20
    patience_counter = 0
    n_epochs = 200

    for _ in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(X_train_num_t, X_train_cat_t).squeeze(-1)
        y_train_expanded = y_train_t.unsqueeze(1).expand_as(logits)

        loss = criterion(logits, y_train_expanded)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_num_t, X_val_cat_t).squeeze(-1)
            val_probs = torch.sigmoid(val_logits).mean(dim=1).detach().cpu().numpy()

        val_auc = roc_auc_score(y_val, val_probs)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_num_t, X_val_cat_t).squeeze(-1)
        val_probs = torch.sigmoid(val_logits).mean(dim=1).detach().cpu().numpy()

    return val_probs


def train_predict_candidate(candidate_name, train_df, val_df, features):
    if candidate_name == "catboost_under5to1":
        return train_predict_catboost(train_df, val_df, features)

    if candidate_name == "xgboost_under5to1":
        return train_predict_xgboost(train_df, val_df, features)

    if candidate_name == "logistic_regression_balanced":
        return train_predict_logistic(train_df, val_df, features)

    if candidate_name == "random_forest_under5to1":
        return train_predict_random_forest(train_df, val_df, features)

    if candidate_name == "tabm_original_weight":
        return train_predict_tabm(train_df, val_df, features)

    if candidate_name == "soft_voting_cat_xgb_rf":
        cat_prob = train_predict_catboost(train_df, val_df, features)
        xgb_prob = train_predict_xgboost(train_df, val_df, features)
        rf_prob = train_predict_random_forest(train_df, val_df, features)
        return (cat_prob + xgb_prob + rf_prob) / 3.0

    raise ValueError(f"Unknown candidate: {candidate_name}")


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    df = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)

    feature_sets = load_feature_sets(FEATURE_SET_PATH)

    if FEATURE_SET_NAME not in feature_sets:
        raise ValueError(f"Feature set not found: {FEATURE_SET_NAME}")

    features = clean_features(feature_sets[FEATURE_SET_NAME], df)

    candidates = [
        "catboost_under5to1",
        "logistic_regression_balanced",
        "random_forest_under5to1",
    ]

    if XGBOOST_AVAILABLE:
        candidates.append("xgboost_under5to1")

    if TABM_AVAILABLE:
        candidates.append("tabm_original_weight")

    if XGBOOST_AVAILABLE:
        candidates.append("soft_voting_cat_xgb_rf")

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )

    fold_rows = []

    print("Repeated CV original model-family comparison started.")
    print(f"Feature set: {FEATURE_SET_NAME}")
    print(f"Feature count: {len(features)}")
    print(f"Rows used: {len(df)}")
    print(f"Positive cases: {int(df[TARGET_COL].sum())}")
    print(f"Negative cases: {int((df[TARGET_COL] == 0).sum())}")
    print(f"Candidates: {candidates}")
    print(f"XGBoost available: {XGBOOST_AVAILABLE}")
    print(f"TabM available: {TABM_AVAILABLE}")
    print("Test set is not loaded or touched.")
    print("")

    X_all = df[features].copy()
    y_all = df[TARGET_COL].astype(int).copy()

    for candidate_name in candidates:
        print(f"Running candidate: {candidate_name}")
        fold_number = 0

        for train_idx, val_idx in cv.split(X_all, y_all):
            fold_number += 1

            train_fold_df = df.iloc[train_idx].copy()
            val_fold_df = df.iloc[val_idx].copy()

            y_val = val_fold_df[TARGET_COL].astype(int).copy()

            try:
                y_prob = train_predict_candidate(candidate_name, train_fold_df, val_fold_df, features)
            except Exception as exc:
                print(f"    Fold {fold_number:02d}: skipped due to error: {exc}")
                continue

            roc_auc = roc_auc_score(y_val, y_prob)
            pr_auc = average_precision_score(y_val, y_prob)

            best_threshold, threshold_rule = get_threshold_metrics(
                y_true=y_val,
                y_prob=y_prob,
                min_recall=MIN_RECALL_FOR_THRESHOLD,
            )

            row = {
                "candidate_name": candidate_name,
                "feature_set_name": FEATURE_SET_NAME,
                "feature_count": len(features),
                "fold_number": fold_number,
                "threshold_selection_rule": threshold_rule,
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

        print("")

    fold_df = pd.DataFrame(fold_rows)

    if fold_df.empty:
        raise RuntimeError("No original model-family comparison results were created.")

    fold_path = OUTPUT_DIR / "01_original_model_family_fold_results.csv"
    fold_df.to_csv(fold_path, index=False)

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

    for candidate_name, group in fold_df.groupby("candidate_name"):
        row = {
            "candidate_name": candidate_name,
            "feature_set_name": group["feature_set_name"].iloc[0],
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

    summary_path = OUTPUT_DIR / "02_original_model_family_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    compact_cols = [
        "candidate_name",
        "feature_set_name",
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

    compact_path = OUTPUT_DIR / "03_original_model_family_compact_ranking.csv"
    summary_df[compact_cols].to_csv(compact_path, index=False)

    metadata = {
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "feature_set_path": str(FEATURE_SET_PATH),
        "feature_set_name": FEATURE_SET_NAME,
        "feature_count": len(features),
        "target_col": TARGET_COL,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "min_recall_for_threshold": MIN_RECALL_FOR_THRESHOLD,
        "test_set_used": False,
        "xgboost_available": XGBOOST_AVAILABLE,
        "tabm_available": TABM_AVAILABLE,
        "candidates": candidates,
    }

    metadata_path = OUTPUT_DIR / "04_original_model_family_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary_txt_path = OUTPUT_DIR / "05_original_model_family_summary.txt"
    lines = []
    lines.append("Repeated CV original model-family comparison complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append("")
    lines.append("Compact ranking:")
    lines.append(summary_df[compact_cols].to_string(index=False))

    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Repeated CV original model-family comparison complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("")
    print("Compact ranking:")
    print(summary_df[compact_cols].to_string(index=False))


if __name__ == "__main__":
    main()