from pathlib import Path
import json
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score, roc_auc_score


TARGET_COL = "target_at_risk"


def read_json(path):
    with open(path, "r") as file:
        return json.load(file)


def get_project_root():








    return Path(__file__).resolve().parents[2]


def calculate_split_distribution(project_root):





    split_folder = project_root / "data" / "processed" / "shared_splits"

    split_files = {
        "train": split_folder / "train.csv",
        "validation": split_folder / "validation.csv",
        "test": split_folder / "test.csv",
    }

    rows = []

    for split_name, file_path in split_files.items():
        df = pd.read_csv(file_path)

        not_at_risk_count = int((df[TARGET_COL] == 0).sum())
        at_risk_count = int((df[TARGET_COL] == 1).sum())
        total_count = int(len(df))
        at_risk_percentage = round((at_risk_count / total_count) * 100, 2)

        rows.append({
            "split": split_name,
            "not_at_risk_0": not_at_risk_count,
            "at_risk_1": at_risk_count,
            "total_rows": total_count,
            "at_risk_percentage": at_risk_percentage,
        })

    usable_dataset_path = project_root / "data" / "processed" / "modeling_dataset_usable_rows.csv"
    usable_df = pd.read_csv(usable_dataset_path)

    not_at_risk_count = int((usable_df[TARGET_COL] == 0).sum())
    at_risk_count = int((usable_df[TARGET_COL] == 1).sum())
    total_count = int(len(usable_df))
    at_risk_percentage = round((at_risk_count / total_count) * 100, 2)

    rows.append({
        "split": "full_usable_dataset",
        "not_at_risk_0": not_at_risk_count,
        "at_risk_1": at_risk_count,
        "total_rows": total_count,
        "at_risk_percentage": at_risk_percentage,
    })

    return pd.DataFrame(rows)


def calculate_class_weights(project_root):













    train_path = project_root / "data" / "processed" / "shared_splits" / "train.csv"
    train_df = pd.read_csv(train_path)

    not_at_risk_count = int((train_df[TARGET_COL] == 0).sum())
    at_risk_count = int((train_df[TARGET_COL] == 1).sum())
    total_count = int(len(train_df))

    ratio_based_positive_weight = not_at_risk_count / at_risk_count


    sklearn_class_0_weight = total_count / (2 * not_at_risk_count)
    sklearn_class_1_weight = total_count / (2 * at_risk_count)

    rows = [
        {
            "model": "CatBoost",
            "weight_method": "manual ratio-based class weights",
            "class_0_weight": 1.0,
            "class_1_weight": ratio_based_positive_weight,
            "formula": "class_1_weight = not_at_risk_train_count / at_risk_train_count",
            "interpretation": "Each at-risk training example was treated as about 19.25 times more important than each not-at-risk example.",
        },
        {
            "model": "Logistic Regression",
            "weight_method": "class_weight='balanced'",
            "class_0_weight": sklearn_class_0_weight,
            "class_1_weight": sklearn_class_1_weight,
            "formula": "weight = total_train_rows / (number_of_classes * class_count)",
            "interpretation": "The minority at-risk class was automatically given higher weight by scikit-learn.",
        },
        {
            "model": "TabM",
            "weight_method": "BCEWithLogitsLoss pos_weight",
            "class_0_weight": 1.0,
            "class_1_weight": ratio_based_positive_weight,
            "formula": "pos_weight = not_at_risk_train_count / at_risk_train_count",
            "interpretation": "The loss function penalised mistakes on at-risk cases about 19.25 times more strongly.",
        },
    ]

    class_weight_df = pd.DataFrame(rows)
    class_weight_df["class_0_weight"] = class_weight_df["class_0_weight"].round(6)
    class_weight_df["class_1_weight"] = class_weight_df["class_1_weight"].round(6)

    return class_weight_df


def calculate_balancing_data_points(project_root):











    train_path = project_root / "data" / "processed" / "shared_splits" / "train.csv"
    train_df = pd.read_csv(train_path)

    not_at_risk_count = int((train_df[TARGET_COL] == 0).sum())
    at_risk_count = int((train_df[TARGET_COL] == 1).sum())

    rows = []

    rows.append({
        "method": "original_training_data",
        "not_at_risk_0_after": not_at_risk_count,
        "at_risk_1_after": at_risk_count,
        "total_rows_after": not_at_risk_count + at_risk_count,
        "majority_rows_removed": 0,
        "minority_rows_added": 0,
        "explanation": "No balancing applied.",
    })

    for ratio in [1, 2, 3, 5]:
        new_not_at_risk_count = at_risk_count * ratio
        rows.append({
            "method": f"undersample_not_at_risk_{ratio}_to_1",
            "not_at_risk_0_after": new_not_at_risk_count,
            "at_risk_1_after": at_risk_count,
            "total_rows_after": new_not_at_risk_count + at_risk_count,
            "majority_rows_removed": not_at_risk_count - new_not_at_risk_count,
            "minority_rows_added": 0,
            "explanation": f"Keep all at-risk rows and reduce not-at-risk rows to a {ratio}:1 ratio.",
        })

    for ratio in [1, 2, 3]:
        new_at_risk_count = int(round(not_at_risk_count / ratio))
        rows.append({
            "method": f"oversample_at_risk_to_{ratio}_to_1",
            "not_at_risk_0_after": not_at_risk_count,
            "at_risk_1_after": new_at_risk_count,
            "total_rows_after": not_at_risk_count + new_at_risk_count,
            "majority_rows_removed": 0,
            "minority_rows_added": new_at_risk_count - at_risk_count,
            "explanation": f"Keep all not-at-risk rows and increase at-risk rows until the ratio is {ratio}:1.",
        })

    return pd.DataFrame(rows)


def load_catboost_class_weight_comparison(project_root):





    file_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_class_weight_comparison"
        / "class_weight_comparison_results.csv"
    )

    if not file_path.exists():
        return pd.DataFrame({
            "message": ["CatBoost class-weight comparison file was not found."]
        })

    df = pd.read_csv(file_path)

    for column in df.columns:
        if df[column].dtype in ["float64", "float32"]:
            df[column] = df[column].round(4)

    return df


def check_final_catboost_precision(project_root):





    result_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_combined_tuned_final_threshold"
        / "final_threshold_results.json"
    )

    results = read_json(result_path)
    screening_result = results["screening_threshold"]

    tn, fp = screening_result["confusion_matrix"][0]
    fn, tp = screening_result["confusion_matrix"][1]

    predicted_at_risk_count = tp + fp
    actual_at_risk_count = tp + fn

    rows = [
        {
            "item": "chosen_threshold",
            "value": screening_result["chosen_threshold"],
        },
        {
            "item": "true_positives",
            "value": tp,
        },
        {
            "item": "false_positives",
            "value": fp,
        },
        {
            "item": "false_negatives",
            "value": fn,
        },
        {
            "item": "true_negatives",
            "value": tn,
        },
        {
            "item": "predicted_at_risk_count",
            "value": predicted_at_risk_count,
        },
        {
            "item": "actual_at_risk_count",
            "value": actual_at_risk_count,
        },
        {
            "item": "precision",
            "value": round(screening_result["precision"], 4),
        },
        {
            "item": "recall",
            "value": round(screening_result["recall"], 4),
        },
        {
            "item": "f1_score",
            "value": round(screening_result["f1_score"], 4),
        },
        {
            "item": "roc_auc",
            "value": round(screening_result["roc_auc"], 4),
        },
        {
            "item": "precision_explanation",
            "value": f"Out of {predicted_at_risk_count} students flagged as at risk, {tp} were actually at risk.",
        },
        {
            "item": "recall_explanation",
            "value": f"Out of {actual_at_risk_count} truly at-risk students, the model caught {tp}.",
        },
    ]

    return pd.DataFrame(rows)


def main():
    project_root = get_project_root()

    output_folder = (
        project_root
        / "outputs"
        / "tables"
        / "supervisor_task_01_class_weights"
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    split_distribution_df = calculate_split_distribution(project_root)
    class_weight_df = calculate_class_weights(project_root)
    balancing_data_points_df = calculate_balancing_data_points(project_root)
    catboost_weight_comparison_df = load_catboost_class_weight_comparison(project_root)
    catboost_precision_df = check_final_catboost_precision(project_root)

    split_distribution_df.to_csv(output_folder / "01_split_class_distribution.csv", index=False)
    class_weight_df.to_csv(output_folder / "02_class_weights_used.csv", index=False)
    balancing_data_points_df.to_csv(output_folder / "03_balancing_data_point_counts.csv", index=False)
    catboost_weight_comparison_df.to_csv(output_folder / "04_catboost_class_weight_comparison.csv", index=False)
    catboost_precision_df.to_csv(output_folder / "05_catboost_precision_check.csv", index=False)

    print("\nSTEP 1 COMPLETED")
    print("\nSaved output files to:")
    print(output_folder)

    print("\n1. Split class distribution")
    print(split_distribution_df.to_string(index=False))

    print("\n2. Class weights used")
    print(class_weight_df[["model", "weight_method", "class_0_weight", "class_1_weight"]].to_string(index=False))

    print("\n3. Data points after balancing or augmentation")
    print(balancing_data_points_df[[
        "method",
        "not_at_risk_0_after",
        "at_risk_1_after",
        "total_rows_after",
        "majority_rows_removed",
        "minority_rows_added"
    ]].to_string(index=False))

    print("\n4. CatBoost class-weight comparison")
    print(catboost_weight_comparison_df.to_string(index=False))

    print("\n5. Final CatBoost precision check")
    print(catboost_precision_df.to_string(index=False))

    print("\nMain explanation for supervisor:")
    print("The training set had 3908 not-at-risk students and 203 at-risk students.")
    print("For CatBoost, the positive class weight was calculated as 3908 / 203 = 19.2512.")
    print("This means each at-risk case was treated as about 19.25 times more important during training.")
    print("This was done because the dataset is highly imbalanced.")
    print("The at-risk class should not be undersampled because it is already the minority class.")
    print("Instead, we should test undersampling the not-at-risk class or oversampling the at-risk class.")


if __name__ == "__main__":
    main()