from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


TARGET_COL = "target_at_risk"

TIME_USE_FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_SNS_time2",
    "SNS_use",
]

PSYCHOSOCIAL_FEATURES = [
    "Age",
    "Gender",
    "RSES_sum",
    "CESD_sum",
]

COMBINED_FEATURES = TIME_USE_FEATURES + PSYCHOSOCIAL_FEATURES

NUMERIC_FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_SNS_time2",
    "SNS_use",
    "Age",
    "RSES_sum",
    "CESD_sum",
]

CATEGORICAL_FEATURES = ["Gender"]

TARGET_RELATED_COLUMNS = [
    "FB1",
    "FB2",
    "FB3",
    "FB4",
    "FB5",
    "FB6",
    "bsmas_total",
    "target_at_risk",
]


def get_project_root():








    return Path(__file__).resolve().parents[2]


def save_dataframe(df, output_folder, filename):
    path = output_folder / filename
    df.to_csv(path, index=False)
    return path


def create_current_feature_set_table():
    rows = []

    for feature in TIME_USE_FEATURES:
        rows.append({
            "feature": feature,
            "feature_group": "time_use",
            "used_in_current_combined_model": True,
            "target_related": feature in TARGET_RELATED_COLUMNS,
            "role": "input_feature",
        })

    for feature in PSYCHOSOCIAL_FEATURES:
        rows.append({
            "feature": feature,
            "feature_group": "psychosocial",
            "used_in_current_combined_model": True,
            "target_related": feature in TARGET_RELATED_COLUMNS,
            "role": "input_feature",
        })

    for feature in TARGET_RELATED_COLUMNS:
        rows.append({
            "feature": feature,
            "feature_group": "target_related",
            "used_in_current_combined_model": False,
            "target_related": True,
            "role": "excluded_from_input_features",
        })

    return pd.DataFrame(rows)


def create_missing_value_summary(train_df, validation_df, test_df):
    datasets = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }

    rows = []

    for dataset_name, df in datasets.items():
        for feature in COMBINED_FEATURES:
            missing_count = int(df[feature].isna().sum())
            missing_percentage = round((missing_count / len(df)) * 100, 4)

            rows.append({
                "dataset": dataset_name,
                "feature": feature,
                "missing_count": missing_count,
                "missing_percentage": missing_percentage,
            })

    return pd.DataFrame(rows)


def create_numeric_summary_by_class(train_df):
    rows = []

    for feature in NUMERIC_FEATURES:
        for class_value in [0, 1]:
            class_df = train_df[train_df[TARGET_COL] == class_value]

            rows.append({
                "feature": feature,
                "target_class": class_value,
                "class_label": "not_at_risk" if class_value == 0 else "at_risk",
                "count": int(class_df[feature].count()),
                "missing_count": int(class_df[feature].isna().sum()),
                "mean": class_df[feature].mean(),
                "median": class_df[feature].median(),
                "standard_deviation": class_df[feature].std(),
                "minimum": class_df[feature].min(),
                "maximum": class_df[feature].max(),
            })

    summary_df = pd.DataFrame(rows)

    numeric_cols = [
        "mean",
        "median",
        "standard_deviation",
        "minimum",
        "maximum",
    ]

    for col in numeric_cols:
        summary_df[col] = summary_df[col].round(4)

    return summary_df


def create_numeric_class_difference_table(train_df):
    rows = []

    for feature in NUMERIC_FEATURES:
        class_0 = train_df[train_df[TARGET_COL] == 0][feature]
        class_1 = train_df[train_df[TARGET_COL] == 1][feature]

        class_0_mean = class_0.mean()
        class_1_mean = class_1.mean()
        mean_difference = class_1_mean - class_0_mean

        class_0_median = class_0.median()
        class_1_median = class_1.median()
        median_difference = class_1_median - class_0_median

        rows.append({
            "feature": feature,
            "not_at_risk_mean": class_0_mean,
            "at_risk_mean": class_1_mean,
            "mean_difference_at_risk_minus_not_at_risk": mean_difference,
            "not_at_risk_median": class_0_median,
            "at_risk_median": class_1_median,
            "median_difference_at_risk_minus_not_at_risk": median_difference,
        })

    diff_df = pd.DataFrame(rows)

    for col in diff_df.columns:
        if col != "feature":
            diff_df[col] = diff_df[col].round(4)

    return diff_df


def create_gender_distribution_by_class(train_df):
    grouped = (
        train_df
        .groupby([TARGET_COL, "Gender"])
        .size()
        .reset_index(name="count")
    )

    class_totals = (
        train_df
        .groupby(TARGET_COL)
        .size()
        .reset_index(name="class_total")
    )

    grouped = grouped.merge(class_totals, on=TARGET_COL, how="left")
    grouped["percentage_within_class"] = round(
        (grouped["count"] / grouped["class_total"]) * 100,
        4
    )

    grouped["class_label"] = grouped[TARGET_COL].map({
        0: "not_at_risk",
        1: "at_risk",
    })

    return grouped[[
        TARGET_COL,
        "class_label",
        "Gender",
        "count",
        "class_total",
        "percentage_within_class",
    ]]


def create_correlation_matrix(train_df):
    corr_df = train_df[NUMERIC_FEATURES].corr(method="spearman")
    corr_df = corr_df.round(4)

    corr_long = (
        corr_df
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    return corr_df, corr_long


def create_high_correlation_pairs(corr_df, threshold=0.80):
    rows = []

    features = list(corr_df.columns)

    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            feature_1 = features[i]
            feature_2 = features[j]
            correlation = corr_df.loc[feature_1, feature_2]

            if abs(correlation) >= threshold:
                rows.append({
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "spearman_correlation": round(correlation, 4),
                    "absolute_correlation": round(abs(correlation), 4),
                    "interpretation": "These features are strongly correlated. One may be redundant, but this must be tested through model experiments before removal.",
                })

    if len(rows) == 0:
        rows.append({
            "feature_1": "none",
            "feature_2": "none",
            "spearman_correlation": 0,
            "absolute_correlation": 0,
            "interpretation": "No numeric feature pairs reached the high-correlation threshold.",
        })

    return pd.DataFrame(rows)


def prepare_encoded_features_for_mutual_information(train_df):
    X = train_df[COMBINED_FEATURES].copy()
    y = train_df[TARGET_COL].astype(int).copy()

    X_numeric = X[NUMERIC_FEATURES].copy()
    X_categorical = X[CATEGORICAL_FEATURES].copy()

    numeric_imputer = SimpleImputer(strategy="median")
    X_numeric_imputed = numeric_imputer.fit_transform(X_numeric)

    categorical_imputer = SimpleImputer(strategy="most_frequent")
    X_categorical_imputed = categorical_imputer.fit_transform(X_categorical)

    ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_categorical_encoded = ordinal_encoder.fit_transform(X_categorical_imputed)

    X_encoded = np.concatenate([X_numeric_imputed, X_categorical_encoded], axis=1)

    encoded_feature_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    discrete_features = [False] * len(NUMERIC_FEATURES) + [True] * len(CATEGORICAL_FEATURES)

    return X_encoded, y, encoded_feature_names, discrete_features


def calculate_mutual_information(train_df):
    X_encoded, y, feature_names, discrete_features = prepare_encoded_features_for_mutual_information(train_df)

    mi_scores = mutual_info_classif(
        X_encoded,
        y,
        discrete_features=discrete_features,
        random_state=42
    )

    mi_df = pd.DataFrame({
        "feature": feature_names,
        "mutual_information_score": mi_scores,
    })

    mi_df["mutual_information_score"] = mi_df["mutual_information_score"].round(6)
    mi_df = mi_df.sort_values("mutual_information_score", ascending=False).reset_index(drop=True)
    mi_df["mutual_information_rank"] = range(1, len(mi_df) + 1)

    return mi_df


def load_final_catboost_model(project_root):
    model_path = project_root / "outputs" / "models" / "catboost_combined_tuned" / "model.joblib"

    if not model_path.exists():
        return None, model_path

    model = joblib.load(model_path)
    return model, model_path


def calculate_catboost_feature_importance(model):
    if model is None:
        return pd.DataFrame({
            "feature": COMBINED_FEATURES,
            "catboost_importance": np.nan,
            "catboost_rank": np.nan,
        })

    importance_values = model.get_feature_importance()

    importance_df = pd.DataFrame({
        "feature": COMBINED_FEATURES,
        "catboost_importance": importance_values,
    })

    importance_df["catboost_importance"] = importance_df["catboost_importance"].round(6)
    importance_df = importance_df.sort_values("catboost_importance", ascending=False).reset_index(drop=True)
    importance_df["catboost_rank"] = range(1, len(importance_df) + 1)

    return importance_df


def calculate_permutation_importance_on_validation(model, validation_df):
    if model is None:
        return pd.DataFrame({
            "feature": COMBINED_FEATURES,
            "permutation_importance_mean_average_precision": np.nan,
            "permutation_importance_std_average_precision": np.nan,
            "permutation_rank_average_precision": np.nan,
        })

    X_val = validation_df[COMBINED_FEATURES].copy()
    y_val = validation_df[TARGET_COL].astype(int).copy()

    X_val["Gender"] = X_val["Gender"].astype(str)

    result = permutation_importance(
        model,
        X_val,
        y_val,
        n_repeats=10,
        random_state=42,
        scoring="average_precision",
        n_jobs=1
    )

    perm_df = pd.DataFrame({
        "feature": COMBINED_FEATURES,
        "permutation_importance_mean_average_precision": result.importances_mean,
        "permutation_importance_std_average_precision": result.importances_std,
    })

    perm_df["permutation_importance_mean_average_precision"] = (
        perm_df["permutation_importance_mean_average_precision"].round(6)
    )
    perm_df["permutation_importance_std_average_precision"] = (
        perm_df["permutation_importance_std_average_precision"].round(6)
    )

    perm_df = perm_df.sort_values(
        "permutation_importance_mean_average_precision",
        ascending=False
    ).reset_index(drop=True)

    perm_df["permutation_rank_average_precision"] = range(1, len(perm_df) + 1)

    return perm_df


def create_feature_selection_recommendation(importance_df, permutation_df, mi_df, high_corr_df):
    recommendation_df = pd.DataFrame({"feature": COMBINED_FEATURES})

    recommendation_df = recommendation_df.merge(
        importance_df,
        on="feature",
        how="left"
    )

    recommendation_df = recommendation_df.merge(
        permutation_df,
        on="feature",
        how="left"
    )

    recommendation_df = recommendation_df.merge(
        mi_df,
        on="feature",
        how="left"
    )

    correlated_features = set()

    for _, row in high_corr_df.iterrows():
        if row["feature_1"] != "none":
            correlated_features.add(row["feature_1"])
            correlated_features.add(row["feature_2"])

    recommendations = []

    for _, row in recommendation_df.iterrows():
        feature = row["feature"]

        catboost_rank = row.get("catboost_rank")
        permutation_rank = row.get("permutation_rank_average_precision")
        mi_rank = row.get("mutual_information_rank")

        strong_evidence_count = 0

        if pd.notna(catboost_rank) and catboost_rank <= 4:
            strong_evidence_count += 1

        if pd.notna(permutation_rank) and permutation_rank <= 4:
            strong_evidence_count += 1

        if pd.notna(mi_rank) and mi_rank <= 4:
            strong_evidence_count += 1

        if strong_evidence_count >= 2:
            recommendation = "keep_for_next_model_experiment"
            reason = "The feature ranks within the top half in at least two feature-importance checks."
        elif feature in correlated_features:
            recommendation = "review_for_possible_redundancy"
            reason = "The feature is strongly correlated with another feature. Removal should only be tested through validation experiments."
        else:
            recommendation = "review_but_do_not_remove_yet"
            reason = "The feature does not consistently rank highly, but it should not be removed without testing a reduced feature model."

        recommendations.append({
            "feature": feature,
            "recommendation": recommendation,
            "reason": reason,
        })

    rec_df = pd.DataFrame(recommendations)

    recommendation_df = recommendation_df.merge(
        rec_df,
        on="feature",
        how="left"
    )

    rank_cols = [
        "catboost_rank",
        "permutation_rank_average_precision",
        "mutual_information_rank",
    ]

    for col in rank_cols:
        if col in recommendation_df.columns:
            recommendation_df[col] = recommendation_df[col].astype("Int64")

    recommendation_df = recommendation_df.sort_values(
        by=["recommendation", "catboost_rank"],
        ascending=[True, True]
    ).reset_index(drop=True)

    return recommendation_df


def create_recommended_feature_sets(recommendation_df):
    keep_features = recommendation_df[
        recommendation_df["recommendation"] == "keep_for_next_model_experiment"
    ]["feature"].tolist()

    if len(keep_features) < 4:
        keep_features = (
            recommendation_df
            .sort_values("catboost_rank")
            .head(5)["feature"]
            .tolist()
        )

    top_5_catboost = (
        recommendation_df
        .sort_values("catboost_rank")
        .head(5)["feature"]
        .tolist()
    )

    top_5_permutation = (
        recommendation_df
        .sort_values("permutation_rank_average_precision")
        .head(5)["feature"]
        .tolist()
    )

    rows = []

    rows.append({
        "feature_set_name": "current_all_8_combined_features",
        "number_of_features": len(COMBINED_FEATURES),
        "features": ", ".join(COMBINED_FEATURES),
        "purpose": "Current baseline combined feature set.",
    })

    rows.append({
        "feature_set_name": "top_features_from_combined_ranking",
        "number_of_features": len(keep_features),
        "features": ", ".join(keep_features),
        "purpose": "Candidate reduced feature set based on agreement across feature-importance checks.",
    })

    rows.append({
        "feature_set_name": "top_5_catboost_importance",
        "number_of_features": len(top_5_catboost),
        "features": ", ".join(top_5_catboost),
        "purpose": "Candidate feature set based on CatBoost internal feature importance.",
    })

    rows.append({
        "feature_set_name": "top_5_permutation_importance",
        "number_of_features": len(top_5_permutation),
        "features": ", ".join(top_5_permutation),
        "purpose": "Candidate feature set based on validation-set permutation importance.",
    })

    return pd.DataFrame(rows)


def plot_bar_chart(df, feature_col, value_col, title, output_path):
    plot_df = df.sort_values(value_col, ascending=True).copy()

    plt.figure(figsize=(9, 5))
    plt.barh(plot_df[feature_col], plot_df[value_col])
    plt.title(title)
    plt.xlabel(value_col)
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_correlation_heatmap(corr_df, output_path):
    plt.figure(figsize=(8, 6))
    plt.imshow(corr_df.values, aspect="auto")
    plt.colorbar(label="Spearman correlation")
    plt.xticks(range(len(corr_df.columns)), corr_df.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr_df.index)), corr_df.index)
    plt.title("Numeric feature correlation matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def create_summary_text(
    output_folder,
    figure_folder,
    model_path,
    missing_df,
    high_corr_df,
    importance_df,
    permutation_df,
    mi_df,
    recommendation_df,
    feature_sets_df,
):
    total_missing = int(missing_df["missing_count"].sum())

    high_corr_count = int(
        len(high_corr_df[high_corr_df["feature_1"] != "none"])
    )

    top_catboost_feature = importance_df.iloc[0]["feature"]
    top_permutation_feature = permutation_df.iloc[0]["feature"]
    top_mi_feature = mi_df.iloc[0]["feature"]

    lines = []

    lines.append("STEP 3 FEATURE INSPECTION SUMMARY")
    lines.append("")
    lines.append("Scope:")
    lines.append("This audit inspected the current combined feature set used by the final CatBoost model.")
    lines.append("")
    lines.append("Current combined features:")
    for feature in COMBINED_FEATURES:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append("Target-related columns excluded from model input:")
    for feature in TARGET_RELATED_COLUMNS:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append(f"Final CatBoost model loaded from: {model_path}")
    lines.append(f"Total missing values in combined features across train, validation, and test: {total_missing}")
    lines.append(f"Number of high-correlation numeric feature pairs: {high_corr_count}")
    lines.append("")
    lines.append(f"Top CatBoost internal importance feature: {top_catboost_feature}")
    lines.append(f"Top validation permutation importance feature: {top_permutation_feature}")
    lines.append(f"Top mutual information feature: {top_mi_feature}")
    lines.append("")
    lines.append("Feature selection note:")
    lines.append("No feature is removed at this stage. The next step should test reduced feature sets using the validation set.")
    lines.append("")
    lines.append("Recommended feature sets for the next model experiment:")
    for _, row in feature_sets_df.iterrows():
        lines.append(f"- {row['feature_set_name']}: {row['features']}")

    lines.append("")
    lines.append(f"Tables saved to: {output_folder}")
    lines.append(f"Figures saved to: {figure_folder}")

    summary_path = output_folder / "11_step3_feature_inspection_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    split_folder = project_root / "data" / "processed" / "shared_splits"

    train_path = split_folder / "train.csv"
    validation_path = split_folder / "validation.csv"
    test_path = split_folder / "test.csv"

    output_folder = (
        project_root
        / "outputs"
        / "tables"
        / "supervisor_task_03_feature_inspection"
    )

    figure_folder = (
        project_root
        / "outputs"
        / "figures"
        / "supervisor_task_03_feature_inspection"
    )

    output_folder.mkdir(parents=True, exist_ok=True)
    figure_folder.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    current_feature_set_df = create_current_feature_set_table()
    missing_df = create_missing_value_summary(train_df, validation_df, test_df)
    numeric_summary_df = create_numeric_summary_by_class(train_df)
    numeric_difference_df = create_numeric_class_difference_table(train_df)
    gender_distribution_df = create_gender_distribution_by_class(train_df)

    corr_df, corr_long_df = create_correlation_matrix(train_df)
    high_corr_df = create_high_correlation_pairs(corr_df, threshold=0.80)

    mi_df = calculate_mutual_information(train_df)

    model, model_path = load_final_catboost_model(project_root)

    importance_df = calculate_catboost_feature_importance(model)
    permutation_df = calculate_permutation_importance_on_validation(model, validation_df)

    recommendation_df = create_feature_selection_recommendation(
        importance_df,
        permutation_df,
        mi_df,
        high_corr_df
    )

    feature_sets_df = create_recommended_feature_sets(recommendation_df)

    save_dataframe(
        current_feature_set_df,
        output_folder,
        "01_current_combined_feature_set.csv"
    )

    save_dataframe(
        missing_df,
        output_folder,
        "02_missing_values_by_split.csv"
    )

    save_dataframe(
        numeric_summary_df,
        output_folder,
        "03_numeric_feature_summary_by_class_train.csv"
    )

    save_dataframe(
        numeric_difference_df,
        output_folder,
        "04_numeric_class_difference_train.csv"
    )

    save_dataframe(
        gender_distribution_df,
        output_folder,
        "05_gender_distribution_by_class_train.csv"
    )

    corr_long_df.to_csv(
        output_folder / "06_numeric_correlation_matrix_train.csv",
        index=False
    )

    save_dataframe(
        high_corr_df,
        output_folder,
        "07_high_correlation_pairs_train.csv"
    )

    save_dataframe(
        mi_df,
        output_folder,
        "08_mutual_information_scores_train.csv"
    )

    save_dataframe(
        importance_df,
        output_folder,
        "09_catboost_feature_importance.csv"
    )

    save_dataframe(
        permutation_df,
        output_folder,
        "10_permutation_importance_validation_average_precision.csv"
    )

    save_dataframe(
        recommendation_df,
        output_folder,
        "11_feature_selection_recommendation.csv"
    )

    save_dataframe(
        feature_sets_df,
        output_folder,
        "12_recommended_feature_sets_for_next_experiment.csv"
    )

    plot_bar_chart(
        importance_df,
        feature_col="feature",
        value_col="catboost_importance",
        title="CatBoost feature importance",
        output_path=figure_folder / "01_catboost_feature_importance.png"
    )

    plot_bar_chart(
        permutation_df,
        feature_col="feature",
        value_col="permutation_importance_mean_average_precision",
        title="Validation permutation importance",
        output_path=figure_folder / "02_permutation_importance_validation.png"
    )

    plot_bar_chart(
        mi_df,
        feature_col="feature",
        value_col="mutual_information_score",
        title="Mutual information scores",
        output_path=figure_folder / "03_mutual_information_scores.png"
    )

    plot_correlation_heatmap(
        corr_df,
        output_path=figure_folder / "04_numeric_correlation_heatmap.png"
    )

    summary_path = create_summary_text(
        output_folder,
        figure_folder,
        model_path,
        missing_df,
        high_corr_df,
        importance_df,
        permutation_df,
        mi_df,
        recommendation_df,
        feature_sets_df,
    )

    print("\nSTEP 3 COMPLETED")
    print("\nSaved tables to:")
    print(output_folder)

    print("\nSaved figures to:")
    print(figure_folder)

    print("\n1. Current combined feature set")
    print(current_feature_set_df.to_string(index=False))

    print("\n2. Missing values by split")
    print(missing_df.to_string(index=False))

    print("\n3. Numeric class differences in training set")
    print(numeric_difference_df.to_string(index=False))

    print("\n4. Gender distribution by class in training set")
    print(gender_distribution_df.to_string(index=False))

    print("\n5. High-correlation numeric feature pairs")
    print(high_corr_df.to_string(index=False))

    print("\n6. Mutual information ranking")
    print(mi_df.to_string(index=False))

    print("\n7. CatBoost feature importance")
    print(importance_df.to_string(index=False))

    print("\n8. Validation permutation importance")
    print(permutation_df.to_string(index=False))

    print("\n9. Feature selection recommendation")
    print(recommendation_df.to_string(index=False))

    print("\n10. Recommended feature sets for next experiment")
    print(feature_sets_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Step 4 should test these feature sets with CatBoost using the validation set before deciding whether to remove any feature.")


if __name__ == "__main__":
    main()