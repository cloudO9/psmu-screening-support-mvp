












from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer


TARGET_COL = "target_at_risk"
NEVER_INPUT = ["source_row_id", "FB1", "FB2", "FB3", "FB4", "FB5", "FB6", "bsmas_total", "target_at_risk"]
EXCLUDED_BY_DEFAULT = ["RSES_avg", "CESD_avg", "weight1", "weight2", "filter_$", "C38a", "C38b"]
CURRENT_8_FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_SNS_time2",
    "SNS_use",
    "Age",
    "Gender",
    "RSES_sum",
    "CESD_sum",
]
TIME_EXPANDED_CLEAN = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "C38a_R",
    "C38b_R",
    "C39a",
    "C40a",
    "Weekly_Internet_time2",
    "Weekly_SNS_time2",
    "Internet_use",
    "SNS_use",
    "internet_total_days",
    "weekend_heavy_ratio",
    "weekend_minus_weekday_hours",
    "weekly_sns_to_internet_ratio",
    "sns_hours_per_sns_day",
    "sns_30day_avg_daily_hours",
]
TIME_RAW_DAILY = [f"C37.{i}" for i in range(1, 9)]
PSYCHOSOCIAL_SUMS = ["Age", "Gender", "RSES_sum", "CESD_sum"]
RSES_ITEMS = ["RSES1", "RSES2", "RSES3", "RSES4", "RSES5", "RSES6", "RSES7", "RSES8", "RSES9", "RSES10"]
CESD_ITEMS = ["CESD1", "CESD2", "CESD3", "CESD4", "CESD5", "CESD6"]
PSYCHOSOCIAL_ITEMS = ["Age", "Gender"] + RSES_ITEMS + CESD_ITEMS
PSYCHOSOCIAL_ENGINEERED = [
    "rses_positive_statement_mean_raw",
    "rses_negative_statement_mean_raw",
    "cesd_affective_mean",
    "cesd_effort_concentration_mean",
]
INTERACTIONS = [
    "sns_x_cesd_sum",
    "sns_x_rses_sum",
    "sns_ratio_x_cesd_sum",
    "weekend_ratio_x_cesd_sum",
    "internet_time_x_cesd_sum",
]
MISSING_INDICATORS = [
    "Age_missing",
    "C38a_R_missing",
    "C38b_R_missing",
    "C39a_missing",
    "C40a_missing",
    "Weekly_Internet_time2_missing",
    "Weekly_SNS_time2_missing",
    "RSES_sum_missing",
    "CESD_sum_missing",
]
INTENSITY_FLAGS = ["weekly_sns_30plus_flag", "weekly_sns_40plus_flag"]


def existing(columns: list[str], df: pd.DataFrame) -> list[str]:
    return [col for col in columns if col in df.columns]


def infer_candidate_columns(train_df: pd.DataFrame, feature_dictionary: pd.DataFrame | None) -> list[str]:
    if feature_dictionary is not None:
        allowed_roles = {"candidate_input", "optional_candidate_input"}
        cols = feature_dictionary.loc[feature_dictionary["model_role"].isin(allowed_roles), "column_name"].tolist()
        return [col for col in cols if col in train_df.columns and col not in NEVER_INPUT and col not in EXCLUDED_BY_DEFAULT]
    return [col for col in train_df.columns if col not in NEVER_INPUT and col not in EXCLUDED_BY_DEFAULT]


def create_feature_set_definitions(train_df: pd.DataFrame, screening_table: pd.DataFrame) -> pd.DataFrame:

    psychosocial_item_pool = existing(RSES_ITEMS + CESD_ITEMS, train_df)
    item_rank = screening_table[screening_table["column_name"].isin(psychosocial_item_pool)].sort_values(
        "mutual_information", ascending=False
    )
    selected_items = item_rank.head(8)["column_name"].tolist()

    compact_engineered = list(
        dict.fromkeys(
            existing(
                [
                    "Age",
                    "Gender",
                    "Weekly_SNS_time2",
                    "Weekly_Internet_time2",
                    "SNS_use",
                    "C39a",
                    "C40a",
                    "weekend_heavy_ratio",
                    "weekly_sns_to_internet_ratio",
                    "sns_hours_per_sns_day",
                    "RSES_sum",
                    "CESD_sum",
                    "sns_x_cesd_sum",
                    "sns_x_rses_sum",
                    "sns_ratio_x_cesd_sum",
                ],
                train_df,
            )
        )
    )

    definitions = [
        {
            "feature_set_name": "current_8_baseline",
            "purpose": "Reproduce the original 8-feature model as the baseline.",
            "feature_count": len(existing(CURRENT_8_FEATURES, train_df)),
            "features": ";".join(existing(CURRENT_8_FEATURES, train_df)),
        },
        {
            "feature_set_name": "time_use_current_only",
            "purpose": "Test the current time-use side of the model only.",
            "feature_count": len(existing(["C37_weekday_sum", "C37_weekend_sum", "Weekly_SNS_time2", "SNS_use"], train_df)),
            "features": ";".join(existing(["C37_weekday_sum", "C37_weekend_sum", "Weekly_SNS_time2", "SNS_use"], train_df)),
        },
        {
            "feature_set_name": "time_use_expanded_clean",
            "purpose": "Test richer time-use features without adding psychosocial variables.",
            "feature_count": len(existing(TIME_EXPANDED_CLEAN, train_df)),
            "features": ";".join(existing(TIME_EXPANDED_CLEAN, train_df)),
        },
        {
            "feature_set_name": "time_use_raw_daily_plus_clean",
            "purpose": "Test whether raw daily internet-use pattern detail adds value beyond clean time-use features.",
            "feature_count": len(existing(TIME_EXPANDED_CLEAN + TIME_RAW_DAILY, train_df)),
            "features": ";".join(existing(TIME_EXPANDED_CLEAN + TIME_RAW_DAILY, train_df)),
        },
        {
            "feature_set_name": "psychosocial_sums_only",
            "purpose": "Test aggregate self-esteem and depressive-symptom variables only with demographics.",
            "feature_count": len(existing(PSYCHOSOCIAL_SUMS, train_df)),
            "features": ";".join(existing(PSYCHOSOCIAL_SUMS, train_df)),
        },
        {
            "feature_set_name": "psychosocial_items_only",
            "purpose": "Test individual RSES and CESD items without RSES_sum or CESD_sum.",
            "feature_count": len(existing(PSYCHOSOCIAL_ITEMS, train_df)),
            "features": ";".join(existing(PSYCHOSOCIAL_ITEMS, train_df)),
        },
        {
            "feature_set_name": "psychosocial_selected_items",
            "purpose": "Use training-only MI to test a compact item-level psychosocial alternative.",
            "feature_count": len(existing(["Age", "Gender"] + selected_items, train_df)),
            "features": ";".join(existing(["Age", "Gender"] + selected_items, train_df)),
        },
        {
            "feature_set_name": "combined_expanded_sums_no_items",
            "purpose": "Use richer time-use plus RSES_sum and CESD_sum, avoiding item-level double representation.",
            "feature_count": len(existing(TIME_EXPANDED_CLEAN + PSYCHOSOCIAL_SUMS + INTERACTIONS, train_df)),
            "features": ";".join(existing(TIME_EXPANDED_CLEAN + PSYCHOSOCIAL_SUMS + INTERACTIONS, train_df)),
        },
        {
            "feature_set_name": "combined_item_level_no_sums",
            "purpose": "Use richer time-use plus item-level psychosocial features, excluding RSES_sum and CESD_sum.",
            "feature_count": len(existing(TIME_EXPANDED_CLEAN + PSYCHOSOCIAL_ITEMS + PSYCHOSOCIAL_ENGINEERED, train_df)),
            "features": ";".join(existing(TIME_EXPANDED_CLEAN + PSYCHOSOCIAL_ITEMS + PSYCHOSOCIAL_ENGINEERED, train_df)),
        },
        {
            "feature_set_name": "combined_compact_engineered",
            "purpose": "Compact final-candidate feature set with selected domain-engineered features and no full item dump.",
            "feature_count": len(compact_engineered),
            "features": ";".join(compact_engineered),
        },
        {
            "feature_set_name": "combined_compact_engineered_plus_missingness",
            "purpose": "Sensitivity test adding missingness indicators to the compact engineered set.",
            "feature_count": len(existing(compact_engineered + MISSING_INDICATORS, train_df)),
            "features": ";".join(existing(compact_engineered + MISSING_INDICATORS, train_df)),
        },
    ]
    return pd.DataFrame(definitions)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    train_path = project_root / "data" / "processed" / "expanded_shared_splits" / "train.csv"
    feature_dictionary_path = project_root / "data" / "processed" / "expanded" / "expanded_feature_dictionary.csv"
    output_dir = project_root / "outputs" / "tables" / "expanded_feature_screening"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    feature_dictionary = pd.read_csv(feature_dictionary_path) if feature_dictionary_path.exists() else None
    candidate_cols = infer_candidate_columns(train_df, feature_dictionary)

    candidate_list = pd.DataFrame({"column_name": candidate_cols})
    if feature_dictionary is not None:
        candidate_list = candidate_list.merge(feature_dictionary, on="column_name", how="left")
    candidate_list.to_csv(output_dir / "01_candidate_feature_list.csv", index=False)

    missingness = pd.DataFrame(
        {
            "column_name": candidate_cols,
            "missing_count_train": [int(train_df[col].isna().sum()) for col in candidate_cols],
            "missing_pct_train": [float(train_df[col].isna().mean()) for col in candidate_cols],
            "unique_count_train": [int(train_df[col].nunique(dropna=True)) for col in candidate_cols],
        }
    ).sort_values(["missing_count_train", "column_name"], ascending=[False, True])
    missingness.to_csv(output_dir / "02_missingness_train_only.csv", index=False)

    y = train_df[TARGET_COL].astype(int)
    association_rows = []
    for col in candidate_cols:
        x = pd.to_numeric(train_df[col], errors="coerce")
        valid = x.notna() & y.notna()
        if valid.sum() < 10 or x.loc[valid].nunique() <= 1:
            corr = np.nan
        else:
            corr = x.loc[valid].corr(y.loc[valid], method="spearman")
        association_rows.append(
            {
                "column_name": col,
                "spearman_corr_with_target": corr,
                "abs_spearman_corr_with_target": abs(corr) if pd.notna(corr) else np.nan,
            }
        )
    spearman_table = pd.DataFrame(association_rows).sort_values(
        "abs_spearman_corr_with_target", ascending=False, na_position="last"
    )
    spearman_table.to_csv(output_dir / "03_spearman_target_association.csv", index=False)

    X = train_df[candidate_cols].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    discrete_mask = [X[col].nunique(dropna=True) <= 10 for col in candidate_cols]
    mi_scores = mutual_info_classif(
        X_imp,
        y,
        discrete_features=discrete_mask,
        random_state=42,
        n_neighbors=3,
    )
    mi_table = pd.DataFrame(
        {
            "column_name": candidate_cols,
            "mutual_information": mi_scores,
            "discrete_feature_in_mi": discrete_mask,
        }
    ).sort_values("mutual_information", ascending=False)
    mi_table.to_csv(output_dir / "04_mutual_information_scores.csv", index=False)

    screening_table = (
        candidate_list.merge(missingness, on="column_name", how="left")
        .merge(spearman_table, on="column_name", how="left")
        .merge(mi_table, on="column_name", how="left")
    )
    screening_table["mi_rank"] = screening_table["mutual_information"].rank(method="min", ascending=False)
    screening_table["abs_spearman_rank"] = screening_table["abs_spearman_corr_with_target"].rank(method="min", ascending=False)
    screening_table = screening_table.sort_values(["mi_rank", "abs_spearman_rank", "column_name"])
    screening_table.to_csv(output_dir / "05_combined_feature_screening_train.csv", index=False)

    numeric_for_corr = X.copy()
    corr = numeric_for_corr.corr(method="spearman", min_periods=50).abs()
    pairs = []
    cols = corr.columns.tolist()
    for i, left in enumerate(cols):
        for right in cols[i + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value) and value >= 0.85:
                pairs.append({"feature_a": left, "feature_b": right, "abs_spearman_corr": float(value)})
    high_corr_pairs = pd.DataFrame(pairs).sort_values("abs_spearman_corr", ascending=False) if pairs else pd.DataFrame(columns=["feature_a", "feature_b", "abs_spearman_corr"])
    high_corr_pairs.to_csv(output_dir / "06_high_correlation_pairs_train.csv", index=False)

    feature_sets = create_feature_set_definitions(train_df, screening_table)
    feature_sets.to_csv(output_dir / "07_feature_set_definitions_for_next_experiment.csv", index=False)

    summary = {
        "train_path": str(train_path),
        "candidate_feature_count": int(len(candidate_cols)),
        "high_corr_pair_count_abs_ge_0_85": int(len(high_corr_pairs)),
        "top_10_mi_features": mi_table.head(10)[["column_name", "mutual_information"]].to_dict(orient="records"),
        "top_10_abs_spearman_features": spearman_table.head(10)[["column_name", "spearman_corr_with_target", "abs_spearman_corr_with_target"]].to_dict(orient="records"),
        "feature_set_count": int(len(feature_sets)),
    }
    with open(output_dir / "08_feature_screening_metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_lines = [
        "Expanded feature screening summary",
        "==================================",
        f"Training split path: {train_path}",
        f"Candidate feature count: {len(candidate_cols)}",
        f"High-correlation pairs with absolute Spearman >= 0.85: {len(high_corr_pairs)}",
        "",
        "Top 10 features by mutual information:",
    ]
    for _, row in mi_table.head(10).iterrows():
        summary_lines.append(f"- {row['column_name']}: {row['mutual_information']:.6f}")
    summary_lines.append("")
    summary_lines.append("Top 10 features by absolute Spearman association with target:")
    for _, row in spearman_table.head(10).iterrows():
        corr_value = row["spearman_corr_with_target"]
        summary_lines.append(f"- {row['column_name']}: {corr_value:.6f}")
    summary_lines.append("")
    summary_lines.append("Important design rule:")
    summary_lines.append("Do not use BSMAS items, bsmas_total, or target_at_risk as model inputs.")
    summary_lines.append("Do not blindly combine RSES_sum/CESD_sum with all individual scale items in the compact final model.")

    (output_dir / "09_feature_screening_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("Expanded feature screening complete.")
    print(f"Output folder: {output_dir}")
    print(f"Candidate feature count: {len(candidate_cols)}")
    print("Top MI features:")
    print(mi_table.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
