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

    output_dir = project_root / "outputs" / "models" / "catboost_class_weight_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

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

    X_train["Gender"] = X_train["Gender"].astype(str)
    X_val["Gender"] = X_val["Gender"].astype(str)

    cat_features = ["Gender"]

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    ratio_weight = negative_count / positive_count

    weight_options = {
        "lighter_weight_10": 10.0,
        "ratio_weight": float(ratio_weight),
        "stronger_weight_30": 30.0
    }

    results = []

    for label, positive_weight in weight_options.items():
        print("=" * 60)
        print(f"Training model: {label}")
        print(f"Positive class weight: {positive_weight:.4f}")

        model = CatBoostClassifier(
            iterations=500,
            depth=4,
            learning_rate=0.03,
            l2_leaf_reg=5,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            verbose=50,
            class_weights=[1.0, positive_weight]
        )

        model.fit(
            X_train,
            y_train,
            cat_features=cat_features,
            eval_set=(X_val, y_val),
            use_best_model=True
        )

        val_prob = model.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)

        val_metrics = evaluate_model(y_val, val_pred, val_prob)

        result = {
            "setting_name": label,
            "positive_class_weight": float(positive_weight),
            "best_iteration": int(model.get_best_iteration()),
            "validation_accuracy": val_metrics["accuracy"],
            "validation_precision": val_metrics["precision"],
            "validation_recall": val_metrics["recall"],
            "validation_f1_score": val_metrics["f1_score"],
            "validation_roc_auc": val_metrics["roc_auc"]
        }

        results.append(result)

        print("\nValidation metrics:")
        print(json.dumps(result, indent=4))

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "class_weight_comparison_results.csv", index=False)

    print("\nFinal comparison table:")
    print(results_df.to_string(index=False))

    best_by_recall = results_df.sort_values("validation_recall", ascending=False).iloc[0]
    best_by_f1 = results_df.sort_values("validation_f1_score", ascending=False).iloc[0]
    best_by_auc = results_df.sort_values("validation_roc_auc", ascending=False).iloc[0]

    summary = {
        "best_by_recall": best_by_recall.to_dict(),
        "best_by_f1": best_by_f1.to_dict(),
        "best_by_auc": best_by_auc.to_dict()
    }

    with open(output_dir / "class_weight_comparison_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\nBest by recall:")
    print(best_by_recall)

    print("\nBest by F1:")
    print(best_by_f1)

    print("\nBest by ROC-AUC:")
    print(best_by_auc)


if __name__ == "__main__":
    main()