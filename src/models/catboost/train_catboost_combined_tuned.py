from pathlib import Path
import json
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
import joblib


def evaluate_model(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }


def main():
    project_root = Path(__file__).resolve().parents[3]

    train_path = project_root / "data" / "processed" / "shared_splits" / "train.csv"
    val_path = project_root / "data" / "processed" / "shared_splits" / "validation.csv"
    test_path = project_root / "data" / "processed" / "shared_splits" / "test.csv"

    output_dir = project_root / "outputs" / "models" / "catboost_combined_tuned"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    feature_cols = [
        "C37_weekday_sum",
        "C37_weekend_sum",
        "Weekly_SNS_time2",
        "SNS_use",
        "Age",
        "Gender",
        "RSES_sum",
        "CESD_sum"
    ]

    target_col = "target_at_risk"

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].copy()

    X_val = val_df[feature_cols].copy()
    y_val = val_df[target_col].copy()

    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].copy()


    X_train["Gender"] = X_train["Gender"].astype(str)
    X_val["Gender"] = X_val["Gender"].astype(str)
    X_test["Gender"] = X_test["Gender"].astype(str)

    cat_features = ["Gender"]


    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    positive_class_weight = negative_count / positive_count

    print("Training class distribution:")
    print(f"Negative class count: {negative_count}")
    print(f"Positive class count: {positive_count}")
    print(f"Positive class weight: {positive_class_weight:.4f}")


    model = CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=5,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=50,
        class_weights=[1.0, positive_class_weight]
    )

    print("\nTraining final tuned CatBoost (combined features)...")
    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        use_best_model=True
    )

    val_prob = model.predict_proba(X_val)[:, 1]
    val_pred = (val_prob >= 0.5).astype(int)

    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)

    val_metrics = evaluate_model(y_val, val_pred, val_prob)
    test_metrics = evaluate_model(y_test, test_pred, test_prob)

    metrics = {
        "feature_group": "combined",
        "model": "catboost_tuned",
        "best_settings": {
            "depth": 4,
            "learning_rate": 0.03,
            "l2_leaf_reg": 5
        },
        "class_weighting": {
            "negative_class_weight": 1.0,
            "positive_class_weight": float(positive_class_weight)
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "best_iteration": int(model.get_best_iteration())
    }

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    val_predictions_df = val_df.copy()
    val_predictions_df["predicted_probability"] = val_prob
    val_predictions_df["predicted_class"] = val_pred
    val_predictions_df.to_csv(output_dir / "validation_predictions.csv", index=False)

    test_predictions_df = test_df.copy()
    test_predictions_df["predicted_probability"] = test_prob
    test_predictions_df["predicted_class"] = test_pred
    test_predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)

    joblib.dump(model, output_dir / "model.joblib")

    print("\nValidation metrics:")
    print(json.dumps(val_metrics, indent=4))

    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=4))

    print(f"\nBest iteration: {model.get_best_iteration()}")
    print(f"\nSaved outputs in: {output_dir}")


if __name__ == "__main__":
    main()