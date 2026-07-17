from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier, Pool


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "validation.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "test.csv"

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_selected_model"
    / "final_selected_catboost_model.cbm"
)

FEATURE_LIST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_selected_model"
    / "final_selected_feature_list.csv"
)

FINAL_TEST_PRED_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "final_selected_model_artifacts"
    / "05_test_predictions_final_calibrated_sigmoid.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_explainability"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "final_explainability"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
MODEL_LABEL = "final_tuned_catboost_run22"
SCREENING_PRED_COL = "screening_prediction"
RAW_PROB_COL = "model_probability"


def load_feature_list(path):
    if not path.exists():
        raise FileNotFoundError(f"Feature list not found: {path}")

    df = pd.read_csv(path)

    if "feature_name" not in df.columns:
        raise ValueError(f"feature_name column not found. Columns: {list(df.columns)}")

    return df["feature_name"].dropna().astype(str).tolist()


def load_model(path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def prepare_xy(df, features):
    X = df[features].copy()
    y = df[TARGET_COL].astype(int).copy()

    cat_features = []

    if "Gender" in features:
        cat_features.append("Gender")
        X["Gender"] = X["Gender"].astype("string").fillna("missing")

    return X, y, cat_features


def create_feature_importance_tables(model, feature_names, train_pool):
    prediction_values_change = model.get_feature_importance(
        type="PredictionValuesChange"
    )

    pvc_df = pd.DataFrame(
        {
            "feature_name": feature_names,
            "prediction_values_change_importance": prediction_values_change,
        }
    ).sort_values(
        by="prediction_values_change_importance",
        ascending=False,
    ).reset_index(drop=True)

    try:
        loss_function_change = model.get_feature_importance(
            data=train_pool,
            type="LossFunctionChange",
        )

        lfc_df = pd.DataFrame(
            {
                "feature_name": feature_names,
                "loss_function_change_importance": loss_function_change,
            }
        ).sort_values(
            by="loss_function_change_importance",
            ascending=False,
        ).reset_index(drop=True)

    except Exception:
        lfc_df = pd.DataFrame(
            {
                "feature_name": feature_names,
                "loss_function_change_importance": np.nan,
            }
        )

    return pvc_df, lfc_df


def compute_shap_tables(model, test_pool, X_test, y_test, test_predictions, feature_names):
    shap_values_full = model.get_feature_importance(
        data=test_pool,
        type="ShapValues",
    )

    shap_values = shap_values_full[:, :-1]
    expected_values = shap_values_full[:, -1]

    shap_df = pd.DataFrame(shap_values, columns=feature_names)

    global_rows = []

    for feature in feature_names:
        values = shap_df[feature].to_numpy()

        global_rows.append(
            {
                "feature_name": feature,
                "mean_abs_shap": float(np.mean(np.abs(values))),
                "mean_shap": float(np.mean(values)),
                "median_abs_shap": float(np.median(np.abs(values))),
                "positive_contribution_rate": float(np.mean(values > 0)),
                "negative_contribution_rate": float(np.mean(values < 0)),
            }
        )

    global_shap_df = pd.DataFrame(global_rows).sort_values(
        by="mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)

    direction_rows = []

    for feature in feature_names:
        shap_values_feature = shap_df[feature]
        feature_values = X_test[feature]

        row = {
            "feature_name": feature,
            "mean_abs_shap": float(np.mean(np.abs(shap_values_feature))),
            "mean_shap": float(np.mean(shap_values_feature)),
            "positive_contribution_rate": float(np.mean(shap_values_feature > 0)),
            "negative_contribution_rate": float(np.mean(shap_values_feature < 0)),
            "feature_type": "categorical" if feature == "Gender" else "numeric",
            "spearman_feature_value_vs_shap": np.nan,
            "mean_feature_value_when_shap_positive": np.nan,
            "mean_feature_value_when_shap_negative": np.nan,
        }

        if feature != "Gender":
            numeric_values = pd.to_numeric(feature_values, errors="coerce")

            temp = pd.DataFrame(
                {
                    "feature_value": numeric_values,
                    "shap_value": shap_values_feature,
                }
            ).dropna()

            if len(temp) > 2:
                if temp["feature_value"].nunique() > 1 and temp["shap_value"].nunique() > 1:
                    row["spearman_feature_value_vs_shap"] = float(
                        temp["feature_value"].corr(temp["shap_value"], method="spearman")
                    )

                positive_part = temp[temp["shap_value"] > 0]
                negative_part = temp[temp["shap_value"] < 0]

                if len(positive_part) > 0:
                    row["mean_feature_value_when_shap_positive"] = float(
                        positive_part["feature_value"].mean()
                    )

                if len(negative_part) > 0:
                    row["mean_feature_value_when_shap_negative"] = float(
                        negative_part["feature_value"].mean()
                    )

        direction_rows.append(row)

    direction_df = pd.DataFrame(direction_rows).sort_values(
        by="mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)

    enriched = test_predictions.copy()

    if "true_label" not in enriched.columns:
        enriched["true_label"] = y_test.values

    if SCREENING_PRED_COL not in enriched.columns:
        enriched[SCREENING_PRED_COL] = (
            enriched[RAW_PROB_COL].astype(float) >= 0.30
        ).astype(int)

    enriched["expected_value_log_odds"] = expected_values

    enriched["confusion_group"] = np.select(
        [
            (enriched["true_label"] == 1) & (enriched[SCREENING_PRED_COL] == 1),
            (enriched["true_label"] == 0) & (enriched[SCREENING_PRED_COL] == 1),
            (enriched["true_label"] == 1) & (enriched[SCREENING_PRED_COL] == 0),
            (enriched["true_label"] == 0) & (enriched[SCREENING_PRED_COL] == 0),
        ],
        [
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
        ],
        default="unknown",
    )

    group_rows = []

    for group_name in [
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ]:
        mask = enriched["confusion_group"] == group_name

        if int(mask.sum()) == 0:
            continue

        group_shap = shap_df.loc[mask.values, :]

        for feature in feature_names:
            group_rows.append(
                {
                    "confusion_group": group_name,
                    "group_count": int(mask.sum()),
                    "feature_name": feature,
                    "mean_abs_shap": float(np.mean(np.abs(group_shap[feature]))),
                    "mean_shap": float(np.mean(group_shap[feature])),
                }
            )

    group_df = pd.DataFrame(group_rows)

    if len(group_df) > 0:
        group_df = (
            group_df.sort_values(
                by=["confusion_group", "mean_abs_shap"],
                ascending=[True, False],
            )
            .groupby("confusion_group", as_index=False)
            .head(15)
            .reset_index(drop=True)
        )

    local_rows = []

    for row_idx in range(len(shap_df)):
        row_shap = shap_df.iloc[row_idx]
        top_contributors = row_shap.abs().sort_values(ascending=False).head(5).index.tolist()

        base_info = {
            "row_position_in_test_split": int(row_idx),
            "true_label": int(enriched.iloc[row_idx]["true_label"]),
            "screening_prediction": int(enriched.iloc[row_idx][SCREENING_PRED_COL]),
            "confusion_group": enriched.iloc[row_idx]["confusion_group"],
        }

        if RAW_PROB_COL in enriched.columns:
            base_info["model_probability"] = float(enriched.iloc[row_idx][RAW_PROB_COL])

        if "final_calibrated_probability" in enriched.columns:
            base_info["final_calibrated_probability"] = float(
                enriched.iloc[row_idx]["final_calibrated_probability"]
            )

        if "final_risk_band" in enriched.columns:
            base_info["final_risk_band"] = enriched.iloc[row_idx]["final_risk_band"]

        for rank, feature in enumerate(top_contributors, start=1):
            local_row = base_info.copy()
            local_row["rank"] = rank
            local_row["feature_name"] = feature
            local_row["feature_value"] = X_test.iloc[row_idx][feature]
            local_row["shap_value"] = float(row_shap[feature])
            local_row["abs_shap_value"] = float(abs(row_shap[feature]))
            local_rows.append(local_row)

    local_top_df = pd.DataFrame(local_rows)

    top_features = global_shap_df["feature_name"].head(20).tolist()

    shap_top20_wide = shap_df[top_features].copy()
    shap_top20_wide["row_position_in_test_split"] = range(len(shap_top20_wide))
    shap_top20_wide["true_label"] = y_test.values
    shap_top20_wide["confusion_group"] = enriched["confusion_group"].values

    return (
        global_shap_df,
        direction_df,
        group_df,
        local_top_df,
        shap_top20_wide,
        enriched,
    )


def create_bar_plot(df, value_col, title, output_path, top_n=20):
    try:
        import matplotlib.pyplot as plt

        plot_df = df.head(top_n).iloc[::-1].copy()

        plt.figure(figsize=(9, max(5, top_n * 0.32)))
        plt.barh(plot_df["feature_name"], plot_df[value_col])
        plt.xlabel(value_col)
        plt.ylabel("Feature")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()

    except Exception as exc:
        print(f"Could not create plot {output_path}: {exc}")


def create_group_plots(group_df):
    try:
        import matplotlib.pyplot as plt

        if len(group_df) == 0:
            return

        for group_name in group_df["confusion_group"].unique():
            plot_df = group_df[group_df["confusion_group"] == group_name].head(10).iloc[::-1]

            plt.figure(figsize=(9, 5))
            plt.barh(plot_df["feature_name"], plot_df["mean_abs_shap"])
            plt.xlabel("Mean absolute SHAP")
            plt.ylabel("Feature")
            plt.title(f"Top SHAP features: {group_name}")
            plt.tight_layout()
            plt.savefig(
                FIGURE_DIR / f"03_group_shap_top_features_{group_name}.png",
                dpi=200,
            )
            plt.close()

    except Exception as exc:
        print(f"Could not create group SHAP plots: {exc}")


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    if not FINAL_TEST_PRED_PATH.exists():
        raise FileNotFoundError(f"Final test predictions not found: {FINAL_TEST_PRED_PATH}")

    test_predictions = pd.read_csv(FINAL_TEST_PRED_PATH)

    features = load_feature_list(FEATURE_LIST_PATH)

    missing_features = [feature for feature in features if feature not in train_df.columns]

    if missing_features:
        raise ValueError(f"Missing features in train split: {missing_features}")

    model = load_model(MODEL_PATH)

    X_train, y_train, cat_features = prepare_xy(train_df, features)
    X_val, y_val, _ = prepare_xy(val_df, features)
    X_test, y_test, _ = prepare_xy(test_df, features)

    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

    print("Final explainability started.")
    print(f"Model path: {MODEL_PATH}")
    print(f"Feature count: {len(features)}")
    print(f"Train rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")
    print("")

    pvc_df, lfc_df = create_feature_importance_tables(
        model=model,
        feature_names=features,
        train_pool=train_pool,
    )

    (
        global_shap_df,
        direction_df,
        group_df,
        local_top_df,
        shap_top20_wide,
        enriched_test_predictions,
    ) = compute_shap_tables(
        model=model,
        test_pool=test_pool,
        X_test=X_test,
        y_test=y_test,
        test_predictions=test_predictions,
        feature_names=features,
    )

    pvc_path = OUTPUT_DIR / "01_prediction_values_change_importance.csv"
    lfc_path = OUTPUT_DIR / "02_loss_function_change_importance.csv"
    global_shap_path = OUTPUT_DIR / "03_global_shap_importance_test.csv"
    direction_path = OUTPUT_DIR / "04_shap_direction_summary_test.csv"
    group_path = OUTPUT_DIR / "05_group_shap_top_features_test.csv"
    local_path = OUTPUT_DIR / "06_local_top_shap_contributors_test.csv"
    shap_top20_path = OUTPUT_DIR / "07_shap_values_top20_test_wide.csv"
    enriched_test_path = OUTPUT_DIR / "08_test_predictions_with_explainability_groups.csv"

    pvc_df.to_csv(pvc_path, index=False)
    lfc_df.to_csv(lfc_path, index=False)
    global_shap_df.to_csv(global_shap_path, index=False)
    direction_df.to_csv(direction_path, index=False)
    group_df.to_csv(group_path, index=False)
    local_top_df.to_csv(local_path, index=False)
    shap_top20_wide.to_csv(shap_top20_path, index=False)
    enriched_test_predictions.to_csv(enriched_test_path, index=False)

    create_bar_plot(
        pvc_df,
        "prediction_values_change_importance",
        "CatBoost feature importance",
        FIGURE_DIR / "01_catboost_feature_importance_top20.png",
        top_n=20,
    )

    create_bar_plot(
        global_shap_df,
        "mean_abs_shap",
        "Global SHAP importance on test set",
        FIGURE_DIR / "02_global_shap_importance_top20.png",
        top_n=20,
    )

    create_group_plots(group_df)

    metadata = {
        "model_label": MODEL_LABEL,
        "model_path": str(MODEL_PATH),
        "feature_list_path": str(FEATURE_LIST_PATH),
        "test_predictions_path": str(FINAL_TEST_PRED_PATH),
        "target_col": TARGET_COL,
        "feature_count": len(features),
        "cat_features": cat_features,
        "explainability_scope": [
            "CatBoost PredictionValuesChange importance",
            "CatBoost LossFunctionChange importance",
            "SHAP global importance on test set",
            "SHAP direction summary",
            "SHAP top features by confusion group",
            "Local top SHAP contributors per test row",
        ],
        "outputs": {
            "prediction_values_change_importance": str(pvc_path),
            "loss_function_change_importance": str(lfc_path),
            "global_shap_importance_test": str(global_shap_path),
            "shap_direction_summary_test": str(direction_path),
            "group_shap_top_features_test": str(group_path),
            "local_top_shap_contributors_test": str(local_path),
            "shap_values_top20_test_wide": str(shap_top20_path),
            "test_predictions_with_explainability_groups": str(enriched_test_path),
        },
    }

    metadata_path = OUTPUT_DIR / "09_final_explainability_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary_path = OUTPUT_DIR / "10_final_explainability_summary.txt"

    lines = []
    lines.append("Final explainability complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append(f"Figure folder: {FIGURE_DIR}")
    lines.append("")
    lines.append("Top CatBoost feature importance:")
    lines.append(pvc_df.head(15).to_string(index=False))
    lines.append("")
    lines.append("Top global SHAP importance:")
    lines.append(global_shap_df.head(15).to_string(index=False))
    lines.append("")
    lines.append("Top SHAP direction summary:")
    lines.append(direction_df.head(15).to_string(index=False))
    lines.append("")
    lines.append("Top SHAP features by confusion group:")
    lines.append(group_df.head(30).to_string(index=False))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Final explainability complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Figure folder: {FIGURE_DIR}")
    print("")
    print("Top CatBoost feature importance:")
    print(pvc_df.head(15).to_string(index=False))
    print("")
    print("Top global SHAP importance:")
    print(global_shap_df.head(15).to_string(index=False))
    print("")
    print("Top SHAP direction summary:")
    print(direction_df.head(15).to_string(index=False))
    print("")
    print("Top SHAP features by confusion group:")
    print(group_df.head(30).to_string(index=False))


if __name__ == "__main__":
    main()