from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score


def evaluate_thresholds(y_true, y_prob, thresholds):
    results = []

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        results.append({
            "threshold": round(float(threshold), 4),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        })

    return pd.DataFrame(results)


def main():
    project_root = Path(__file__).resolve().parents[2]

    val_predictions_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_combined_tuned"
        / "validation_predictions.csv"
    )

    output_dir = (
        project_root
        / "outputs"
        / "models"
        / "catboost_combined_tuned"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading validation predictions from: {val_predictions_path}")
    df = pd.read_csv(val_predictions_path)

    y_true = df["target_at_risk"]
    y_prob = df["predicted_probability"]




    broad_thresholds = [round(x, 2) for x in [i / 100 for i in range(5, 100, 5)]]
    broad_results_df = evaluate_thresholds(y_true, y_prob, broad_thresholds)

    broad_results_path = output_dir / "threshold_tuning_broad_results.csv"
    broad_results_df.to_csv(broad_results_path, index=False)

    print("\nBroad threshold tuning results:")
    print(broad_results_df.to_string(index=False))

    best_broad_row = broad_results_df.sort_values("f1_score", ascending=False).iloc[0]
    best_broad_threshold = float(best_broad_row["threshold"])

    print("\nBest broad threshold by F1-score:")
    print(best_broad_row)





    lower_bound = max(0.01, best_broad_threshold - 0.05)
    upper_bound = min(0.99, best_broad_threshold + 0.05)

    fine_thresholds = [round(x, 2) for x in [lower_bound + i * 0.01 for i in range(int(round((upper_bound - lower_bound) / 0.01)) + 1)]]

    fine_results_df = evaluate_thresholds(y_true, y_prob, fine_thresholds)
    fine_results_path = output_dir / "threshold_tuning_fine_results.csv"
    fine_results_df.to_csv(fine_results_path, index=False)

    print("\nFine threshold tuning results:")
    print(fine_results_df.to_string(index=False))

    best_fine_row = fine_results_df.sort_values("f1_score", ascending=False).iloc[0]

    print("\nBest fine threshold by F1-score:")
    print(best_fine_row)


if __name__ == "__main__":
    main()