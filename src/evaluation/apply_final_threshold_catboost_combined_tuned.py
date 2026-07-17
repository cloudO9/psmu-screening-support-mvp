from pathlib import Path
import json
import pandas as pd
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
    project_root = Path(__file__).resolve().parents[2]

    test_predictions_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_combined_tuned"
        / "test_predictions.csv"
    )

    output_dir = (
        project_root
        / "outputs"
        / "models"
        / "catboost_combined_tuned_final_threshold"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading test predictions from: {test_predictions_path}")
    df = pd.read_csv(test_predictions_path)

    y_true = df["target_at_risk"]
    y_prob = df["predicted_probability"]

    thresholds_to_check = {
        "screening_threshold": 0.45,
        "best_f1_threshold": 0.64
    }

    all_results = {}

    for label, threshold in thresholds_to_check.items():
        y_pred = (y_prob >= threshold).astype(int)

        metrics = evaluate_model(y_true, y_pred, y_prob)
        metrics["chosen_threshold"] = threshold

        all_results[label] = metrics

        result_df = df.copy()
        result_df["predicted_class"] = y_pred
        result_df.to_csv(output_dir / f"test_predictions_{label}.csv", index=False)

        print(f"\nResults for {label} ({threshold}):")
        print(json.dumps(metrics, indent=4))

    with open(output_dir / "final_threshold_results.json", "w") as f:
        json.dump(all_results, f, indent=4)

    print(f"\nSaved outputs in: {output_dir}")


if __name__ == "__main__":
    main()