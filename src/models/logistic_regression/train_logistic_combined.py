from pathlib import Path
import json
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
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

    output_dir = project_root / "outputs" / "models" / "logistic_regression_combined"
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

    numeric_features = feature_cols

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features)
    ])

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    print("Training Logistic Regression (combined features)...")
    pipeline.fit(X_train, y_train)

    val_pred = pipeline.predict(X_val)
    val_prob = pipeline.predict_proba(X_val)[:, 1]

    test_pred = pipeline.predict(X_test)
    test_prob = pipeline.predict_proba(X_test)[:, 1]

    val_metrics = evaluate_model(y_val, val_pred, val_prob)
    test_metrics = evaluate_model(y_test, test_pred, test_prob)

    metrics = {
        "feature_group": "combined",
        "model": "logistic_regression",
        "class_weight": "balanced",
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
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

    joblib.dump(pipeline, output_dir / "model.joblib")

    print("\nValidation metrics:")
    print(json.dumps(val_metrics, indent=4))

    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=4))

    print(f"\nSaved outputs in: {output_dir}")


if __name__ == "__main__":
    main()