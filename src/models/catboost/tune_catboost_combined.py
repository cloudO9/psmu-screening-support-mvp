from pathlib import Path
import json
import itertools
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def evaluate_model(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob))
    }


def main():
    project_root = Path(__file__).resolve().parents[3]

    train_path = project_root / "data" / "processed" / "shared_splits" / "train.csv"
    val_path = project_root / "data" / "processed" / "shared_splits" / "validation.csv"

    output_dir = project_root / "outputs" / "models" / "catboost_combined_tuning"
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
    positive_class_weight = negative_count / positive_count

    depth_values = [4, 6, 8]
    learning_rate_values = [0.03, 0.05, 0.1]
    l2_values = [3, 5, 7]

    results = []
    run_number = 0

    for depth, learning_rate, l2_leaf_reg in itertools.product(
        depth_values, learning_rate_values, l2_values
    ):
        run_number += 1
        print("=" * 60)
        print(
            f"Run {run_number}: depth={depth}, "
            f"learning_rate={learning_rate}, l2_leaf_reg={l2_leaf_reg}"
        )

        model = CatBoostClassifier(
            iterations=500,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            verbose=0,
            class_weights=[1.0, positive_class_weight]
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
            "run_number": run_number,
            "depth": depth,
            "learning_rate": learning_rate,
            "l2_leaf_reg": l2_leaf_reg,
            "best_iteration": int(model.get_best_iteration()),
            "validation_accuracy": val_metrics["accuracy"],
            "validation_precision": val_metrics["precision"],
            "validation_recall": val_metrics["recall"],
            "validation_f1_score": val_metrics["f1_score"],
            "validation_roc_auc": val_metrics["roc_auc"]
        }

        results.append(result)
        print(json.dumps(result, indent=4))

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="validation_roc_auc",
        ascending=False
    ).reset_index(drop=True)

    results_path = output_dir / "tuning_results.csv"
    results_df.to_csv(results_path, index=False)

    best_result = results_df.iloc[0].to_dict()

    with open(output_dir / "best_result.json", "w") as f:
        json.dump(best_result, f, indent=4)

    print("\nTuning complete.")
    print(f"Results saved to: {results_path}")
    print("\nBest result:")
    print(json.dumps(best_result, indent=4))


if __name__ == "__main__":
    main()