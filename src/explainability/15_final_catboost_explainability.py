from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from catboost import Pool


TARGET_COL = "target_at_risk"

FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_SNS_time2",
    "SNS_use",
    "Age",
    "Gender",
    "RSES_sum",
    "CESD_sum",
]

CATEGORICAL_FEATURES = ["Gender"]

FINAL_MODEL_VERSION = "catboost_undersample_not_at_risk_3_to_1_ratio_class_weight"
FINAL_THRESHOLD = 0.56


def get_project_root():








    return Path(__file__).resolve().parents[2]


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def prepare_catboost_pool(df):
    X = df[FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()

    X["Gender"] = X["Gender"].astype(str)

    pool = Pool(
        data=X,
        label=y,
        cat_features=CATEGORICAL_FEATURES,
    )

    return X, y, pool


def create_feature_importance_table(model):
    importance_values = model.get_feature_importance(type="FeatureImportance")

    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "catboost_feature_importance": importance_values,
    })

    importance_df["catboost_feature_importance"] = (
        importance_df["catboost_feature_importance"].round(6)
    )

    importance_df = importance_df.sort_values(
        "catboost_feature_importance",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["rank"] = range(1, len(importance_df) + 1)

    return importance_df


def calculate_shap_values(model, pool):





    shap_values = model.get_feature_importance(
        data=pool,
        type="ShapValues",
    )

    feature_shap_values = shap_values[:, :-1]
    expected_value = shap_values[:, -1]

    return feature_shap_values, expected_value


def create_shap_global_importance_table(feature_shap_values):
    mean_abs_shap = np.abs(feature_shap_values).mean(axis=0)
    mean_signed_shap = feature_shap_values.mean(axis=0)

    shap_df = pd.DataFrame({
        "feature": FEATURES,
        "mean_absolute_shap_value": mean_abs_shap,
        "mean_signed_shap_value": mean_signed_shap,
    })

    shap_df["mean_absolute_shap_value"] = shap_df["mean_absolute_shap_value"].round(6)
    shap_df["mean_signed_shap_value"] = shap_df["mean_signed_shap_value"].round(6)

    shap_df["general_direction"] = shap_df["mean_signed_shap_value"].apply(
        lambda value: "increases_risk_on_average" if value > 0 else (
            "decreases_risk_on_average" if value < 0 else "neutral_on_average"
        )
    )

    shap_df = shap_df.sort_values(
        "mean_absolute_shap_value",
        ascending=False,
    ).reset_index(drop=True)

    shap_df["rank"] = range(1, len(shap_df) + 1)

    return shap_df


def create_shap_feature_value_direction_table(X, feature_shap_values):











    rows = []

    for feature_index, feature in enumerate(FEATURES):
        shap_col = feature_shap_values[:, feature_index]

        if feature == "Gender":
            temp_df = pd.DataFrame({
                "feature_value": X[feature].astype(str),
                "shap_value": shap_col,
            })

            grouped = (
                temp_df
                .groupby("feature_value")["shap_value"]
                .mean()
                .reset_index()
            )

            for _, row in grouped.iterrows():
                rows.append({
                    "feature": feature,
                    "analysis_type": "categorical_mean_shap",
                    "feature_value": row["feature_value"],
                    "spearman_correlation_feature_value_vs_shap": np.nan,
                    "mean_shap_value": round(float(row["shap_value"]), 6),
                    "interpretation": "Mean SHAP contribution for this Gender category.",
                })

        else:
            temp_df = pd.DataFrame({
                "feature_value": pd.to_numeric(X[feature], errors="coerce"),
                "shap_value": shap_col,
            }).dropna()

            if len(temp_df) > 1:
                corr = temp_df["feature_value"].corr(
                    temp_df["shap_value"],
                    method="spearman",
                )
            else:
                corr = np.nan

            if pd.isna(corr):
                direction = "not_available"
            elif corr > 0:
                direction = "higher_values_tend_to_increase_predicted_risk"
            elif corr < 0:
                direction = "higher_values_tend_to_decrease_predicted_risk"
            else:
                direction = "no_clear_direction"

            rows.append({
                "feature": feature,
                "analysis_type": "numeric_spearman_correlation",
                "feature_value": "all_numeric_values",
                "spearman_correlation_feature_value_vs_shap": round(float(corr), 6) if not pd.isna(corr) else np.nan,
                "mean_shap_value": round(float(np.mean(shap_col)), 6),
                "interpretation": direction,
            })

    return pd.DataFrame(rows)


def create_prediction_explanation_table(test_df, y_probability, feature_shap_values):
    prediction_df = test_df.copy()

    prediction_df["predicted_probability_at_risk"] = y_probability
    prediction_df["final_threshold"] = FINAL_THRESHOLD
    prediction_df["predicted_at_risk"] = (
        prediction_df["predicted_probability_at_risk"] >= FINAL_THRESHOLD
    ).astype(int)

    prediction_df["prediction_result"] = "not_evaluated"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 1) & (prediction_df["predicted_at_risk"] == 1),
        "prediction_result"
    ] = "true_positive"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 0) & (prediction_df["predicted_at_risk"] == 0),
        "prediction_result"
    ] = "true_negative"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 0) & (prediction_df["predicted_at_risk"] == 1),
        "prediction_result"
    ] = "false_positive"

    prediction_df.loc[
        (prediction_df[TARGET_COL] == 1) & (prediction_df["predicted_at_risk"] == 0),
        "prediction_result"
    ] = "false_negative"

    for feature_index, feature in enumerate(FEATURES):
        prediction_df[f"shap_{feature}"] = feature_shap_values[:, feature_index]

    absolute_shap_df = pd.DataFrame(
        np.abs(feature_shap_values),
        columns=FEATURES,
    )

    top_feature_1 = []
    top_feature_2 = []
    top_feature_3 = []

    for _, row in absolute_shap_df.iterrows():
        ranked_features = row.sort_values(ascending=False).index.tolist()
        top_feature_1.append(ranked_features[0])
        top_feature_2.append(ranked_features[1])
        top_feature_3.append(ranked_features[2])

    prediction_df["top_local_explanation_feature_1"] = top_feature_1
    prediction_df["top_local_explanation_feature_2"] = top_feature_2
    prediction_df["top_local_explanation_feature_3"] = top_feature_3

    return prediction_df


def create_prediction_group_summary(prediction_explanation_df):
    rows = []

    groups = [
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ]

    for group in groups:
        group_df = prediction_explanation_df[
            prediction_explanation_df["prediction_result"] == group
        ].copy()

        row = {
            "prediction_result": group,
            "count": int(len(group_df)),
        }

        if len(group_df) == 0:
            for feature in FEATURES:
                row[f"mean_{feature}"] = np.nan
            rows.append(row)
            continue

        for feature in FEATURES:
            if feature == "Gender":
                row[f"mode_{feature}"] = (
                    group_df[feature].mode().iloc[0]
                    if len(group_df[feature].mode()) > 0
                    else np.nan
                )
            else:
                row[f"mean_{feature}"] = round(float(group_df[feature].mean()), 6)

        rows.append(row)

    return pd.DataFrame(rows)


def plot_horizontal_bar(df, label_col, value_col, title, output_path):
    plot_df = df.sort_values(value_col, ascending=True)

    plt.figure(figsize=(9, 5))
    plt.barh(plot_df[label_col], plot_df[value_col])
    plt.title(title)
    plt.xlabel(value_col)
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_shap_beeswarm_simple(X, feature_shap_values, output_path):




    shap_importance = np.abs(feature_shap_values).mean(axis=0)
    feature_order = np.argsort(shap_importance)

    plt.figure(figsize=(9, 6))

    for position, feature_index in enumerate(feature_order):
        values = feature_shap_values[:, feature_index]
        y_positions = np.random.normal(
            loc=position,
            scale=0.06,
            size=len(values),
        )

        plt.scatter(
            values,
            y_positions,
            s=8,
            alpha=0.45,
        )

    plt.yticks(
        range(len(feature_order)),
        [FEATURES[index] for index in feature_order],
    )
    plt.axvline(0, linewidth=1)
    plt.xlabel("SHAP value")
    plt.ylabel("Feature")
    plt.title("SHAP value distribution on test set")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def create_summary_text(
    output_folder,
    figure_folder,
    feature_importance_df,
    shap_importance_df,
    shap_direction_df,
    prediction_group_summary_df,
):
    top_feature_importance = feature_importance_df.iloc[0]["feature"]
    top_shap_feature = shap_importance_df.iloc[0]["feature"]

    lines = []

    lines.append("STEP 15 FINAL CATBOOST EXPLAINABILITY SUMMARY")
    lines.append("")
    lines.append("Final model:")
    lines.append(FINAL_MODEL_VERSION)
    lines.append("")
    lines.append("Purpose:")
    lines.append("This step explains the final CatBoost model using internal feature importance and SHAP values.")
    lines.append("")
    lines.append("Features used:")
    for feature in FEATURES:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append("Top feature by CatBoost internal feature importance:")
    lines.append(f"- {top_feature_importance}")

    lines.append("")
    lines.append("Top feature by mean absolute SHAP value:")
    lines.append(f"- {top_shap_feature}")

    lines.append("")
    lines.append("SHAP global importance ranking:")
    for _, row in shap_importance_df.iterrows():
        lines.append(
            f"- Rank {row['rank']}: {row['feature']} | "
            f"mean absolute SHAP={row['mean_absolute_shap_value']} | "
            f"average direction={row['general_direction']}"
        )

    lines.append("")
    lines.append("Feature direction notes:")
    for _, row in shap_direction_df.iterrows():
        lines.append(
            f"- {row['feature']} | {row['analysis_type']} | {row['interpretation']}"
        )

    lines.append("")
    lines.append("Prediction group counts:")
    for _, row in prediction_group_summary_df.iterrows():
        lines.append(f"- {row['prediction_result']}: {row['count']}")

    lines.append("")
    lines.append("Methodological note:")
    lines.append("Explainability was applied after final model selection. It was not used to tune the model on the test set.")
    lines.append("")
    lines.append(f"Tables saved to: {output_folder}")
    lines.append(f"Figures saved to: {figure_folder}")

    summary_path = output_folder / "step15_final_catboost_explainability_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    model_path = (
        project_root
        / "outputs"
        / "models"
        / "catboost_balancing_experiments"
        / "undersample_not_at_risk_3_to_1_ratio_class_weight"
        / "model.joblib"
    )

    test_path = (
        project_root
        / "data"
        / "processed"
        / "shared_splits"
        / "test.csv"
    )

    output_folder = (
        project_root
        / "outputs"
        / "tables"
        / "final_catboost_explainability"
    )

    figure_folder = (
        project_root
        / "outputs"
        / "figures"
        / "final_catboost_explainability"
    )

    output_folder.mkdir(parents=True, exist_ok=True)
    figure_folder.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Final CatBoost model not found: {model_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    model = joblib.load(model_path)
    test_df = pd.read_csv(test_path)

    X_test, y_test, test_pool = prepare_catboost_pool(test_df)

    test_probabilities = model.predict_proba(test_pool)[:, 1]

    feature_importance_df = create_feature_importance_table(model)

    feature_shap_values, expected_value = calculate_shap_values(
        model=model,
        pool=test_pool,
    )

    shap_importance_df = create_shap_global_importance_table(
        feature_shap_values=feature_shap_values,
    )

    shap_direction_df = create_shap_feature_value_direction_table(
        X=X_test,
        feature_shap_values=feature_shap_values,
    )

    prediction_explanation_df = create_prediction_explanation_table(
        test_df=test_df,
        y_probability=test_probabilities,
        feature_shap_values=feature_shap_values,
    )

    prediction_group_summary_df = create_prediction_group_summary(
        prediction_explanation_df=prediction_explanation_df,
    )

    feature_importance_df.to_csv(
        output_folder / "01_catboost_feature_importance.csv",
        index=False,
    )

    shap_importance_df.to_csv(
        output_folder / "02_shap_global_importance.csv",
        index=False,
    )

    shap_direction_df.to_csv(
        output_folder / "03_shap_feature_direction_summary.csv",
        index=False,
    )

    prediction_explanation_df.to_csv(
        output_folder / "04_test_prediction_explanations.csv",
        index=False,
    )

    prediction_group_summary_df.to_csv(
        output_folder / "05_prediction_group_summary.csv",
        index=False,
    )

    shap_values_df = pd.DataFrame(
        feature_shap_values,
        columns=[f"shap_{feature}" for feature in FEATURES],
    )

    shap_values_df.to_csv(
        output_folder / "06_raw_test_shap_values.csv",
        index=False,
    )

    explainability_json = {
        "final_model_version": FINAL_MODEL_VERSION,
        "model_path": str(model_path),
        "test_path": str(test_path),
        "features": FEATURES,
        "final_threshold": FINAL_THRESHOLD,
        "expected_value_mean": float(np.mean(expected_value)),
        "top_catboost_feature": feature_importance_df.iloc[0]["feature"],
        "top_shap_feature": shap_importance_df.iloc[0]["feature"],
    }

    save_json(
        explainability_json,
        output_folder / "07_explainability_metadata.json",
    )

    plot_horizontal_bar(
        df=feature_importance_df,
        label_col="feature",
        value_col="catboost_feature_importance",
        title="CatBoost feature importance",
        output_path=figure_folder / "01_catboost_feature_importance.png",
    )

    plot_horizontal_bar(
        df=shap_importance_df,
        label_col="feature",
        value_col="mean_absolute_shap_value",
        title="SHAP global importance",
        output_path=figure_folder / "02_shap_global_importance.png",
    )

    plot_shap_beeswarm_simple(
        X=X_test,
        feature_shap_values=feature_shap_values,
        output_path=figure_folder / "03_shap_value_distribution.png",
    )

    summary_path = create_summary_text(
        output_folder=output_folder,
        figure_folder=figure_folder,
        feature_importance_df=feature_importance_df,
        shap_importance_df=shap_importance_df,
        shap_direction_df=shap_direction_df,
        prediction_group_summary_df=prediction_group_summary_df,
    )

    print("\nSTEP 15 COMPLETED")
    print("\nSaved tables to:")
    print(output_folder)

    print("\nSaved figures to:")
    print(figure_folder)

    print("\n1. CatBoost feature importance")
    print(feature_importance_df.to_string(index=False))

    print("\n2. SHAP global importance")
    print(shap_importance_df.to_string(index=False))

    print("\n3. SHAP feature direction summary")
    print(shap_direction_df.to_string(index=False))

    print("\n4. Prediction group summary")
    print(prediction_group_summary_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("Review explainability results. Then proceed to backend model packaging and app risk-band logic.")


if __name__ == "__main__":
    main()