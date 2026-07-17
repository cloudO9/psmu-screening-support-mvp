










from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyreadstat


BSMAS_ITEMS = ["FB1", "FB2", "FB3", "FB4", "FB5", "FB6"]
TARGET_COLUMNS = ["bsmas_total", "target_at_risk"]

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

DEMOGRAPHIC_FEATURES = ["Age", "Gender"]
TIME_USE_AGGREGATE_FEATURES = [
    "C37_weekday_sum",
    "C37_weekend_sum",
    "Weekly_Internet_time2",
    "Weekly_SNS_time2",
    "Internet_use",
    "SNS_use",
]
TIME_USE_RAW_DAILY_FEATURES = [f"C37.{i}" for i in range(1, 9)]
TIME_USE_CONTINUOUS_FEATURES = ["C38a_R", "C38b_R", "C39a", "C40a"]
TIME_USE_ORIGINAL_CODED_FEATURES = ["C38a", "C38b"]
RSES_ITEMS = ["RSES1", "RSES2", "RSES3", "RSES4", "RSES5", "RSES6", "RSES7", "RSES8", "RSES9", "RSES10"]
RSES_POSITIVE_STATEMENT_ITEMS = ["RSES1", "RSES3", "RSES4", "RSES7", "RSES10"]
RSES_NEGATIVE_STATEMENT_ITEMS = ["RSES2", "RSES5", "RSES6", "RSES8", "RSES9"]
CESD_ITEMS = ["CESD1", "CESD2", "CESD3", "CESD4", "CESD5", "CESD6"]
CESD_AFFECTIVE_ITEMS = ["CESD3", "CESD5"]
CESD_EFFORT_CONCENTRATION_ITEMS = ["CESD2", "CESD4", "CESD6"]
PSYCHOSOCIAL_AGGREGATE_FEATURES = ["RSES_sum", "CESD_sum"]
SURVEY_METADATA = ["weight1", "weight2", "filter_$"]
DUPLICATE_AGGREGATES_EXCLUDED_BY_DEFAULT = ["RSES_avg", "CESD_avg"]


EPSILON = 1e-9


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:

    numerator_num = pd.to_numeric(numerator, errors="coerce")
    denominator_num = pd.to_numeric(denominator, errors="coerce")
    valid = denominator_num > 0
    output = pd.Series(np.nan, index=numerator.index, dtype="float64")
    output.loc[valid] = numerator_num.loc[valid] / denominator_num.loc[valid]
    return output


def require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Required columns are missing from raw dataset: {missing}")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:

    out = df.copy()

    out["internet_total_days"] = out["C37_weekday_sum"] + out["C37_weekend_sum"]
    out["internet_weekly_from_components"] = (
        out["C37_weekday_sum"] * out["C38a_R"] + out["C37_weekend_sum"] * out["C38b_R"]
    )
    out["weekend_heavy_ratio"] = safe_divide(out["C37_weekend_sum"], out["internet_total_days"])
    out["weekday_weekend_day_gap"] = out["C37_weekend_sum"] - out["C37_weekday_sum"]
    out["weekend_minus_weekday_hours"] = out["C38b_R"] - out["C38a_R"]
    out["weekly_sns_to_internet_ratio"] = safe_divide(out["Weekly_SNS_time2"], out["Weekly_Internet_time2"])
    out["sns_hours_per_sns_day"] = safe_divide(out["Weekly_SNS_time2"], out["C39a"])
    out["sns_30day_avg_daily_hours"] = safe_divide(out["C40a"], pd.Series(30.0, index=out.index))

    out["rses_item_mean_raw"] = out[RSES_ITEMS].mean(axis=1, skipna=True)
    out["rses_positive_statement_mean_raw"] = out[RSES_POSITIVE_STATEMENT_ITEMS].mean(axis=1, skipna=True)
    out["rses_negative_statement_mean_raw"] = out[RSES_NEGATIVE_STATEMENT_ITEMS].mean(axis=1, skipna=True)
    out["cesd_item_mean_raw"] = out[CESD_ITEMS].mean(axis=1, skipna=True)
    out["cesd_affective_mean"] = out[CESD_AFFECTIVE_ITEMS].mean(axis=1, skipna=True)
    out["cesd_effort_concentration_mean"] = out[CESD_EFFORT_CONCENTRATION_ITEMS].mean(axis=1, skipna=True)

    out["sns_x_cesd_sum"] = out["Weekly_SNS_time2"] * out["CESD_sum"]
    out["sns_x_rses_sum"] = out["Weekly_SNS_time2"] * out["RSES_sum"]
    out["sns_ratio_x_cesd_sum"] = out["weekly_sns_to_internet_ratio"] * out["CESD_sum"]
    out["weekend_ratio_x_cesd_sum"] = out["weekend_heavy_ratio"] * out["CESD_sum"]
    out["internet_time_x_cesd_sum"] = out["Weekly_Internet_time2"] * out["CESD_sum"]

    fixed_missing_indicator_features = [
        "Age",
        "C38a_R",
        "C38b_R",
        "C39a",
        "C40a",
        "Weekly_Internet_time2",
        "Weekly_SNS_time2",
        "RSES_sum",
        "CESD_sum",
    ]
    for col in fixed_missing_indicator_features:
        out[f"{col}_missing"] = out[col].isna().astype(int)


    out["weekly_sns_30plus_flag"] = (out["Weekly_SNS_time2"] >= 30).astype(float)
    out.loc[out["Weekly_SNS_time2"].isna(), "weekly_sns_30plus_flag"] = np.nan
    out["weekly_sns_40plus_flag"] = (out["Weekly_SNS_time2"] >= 40).astype(float)
    out.loc[out["Weekly_SNS_time2"].isna(), "weekly_sns_40plus_flag"] = np.nan

    return out


def build_feature_dictionary(modeling_df: pd.DataFrame) -> pd.DataFrame:

    engineered_time = [
        "internet_total_days",
        "internet_weekly_from_components",
        "weekend_heavy_ratio",
        "weekday_weekend_day_gap",
        "weekend_minus_weekday_hours",
        "weekly_sns_to_internet_ratio",
        "sns_hours_per_sns_day",
        "sns_30day_avg_daily_hours",
        "weekly_sns_30plus_flag",
        "weekly_sns_40plus_flag",
    ]
    engineered_psychosocial = [
        "rses_item_mean_raw",
        "rses_positive_statement_mean_raw",
        "rses_negative_statement_mean_raw",
        "cesd_item_mean_raw",
        "cesd_affective_mean",
        "cesd_effort_concentration_mean",
    ]
    engineered_interactions = [
        "sns_x_cesd_sum",
        "sns_x_rses_sum",
        "sns_ratio_x_cesd_sum",
        "weekend_ratio_x_cesd_sum",
        "internet_time_x_cesd_sum",
    ]
    missing_indicators = [col for col in modeling_df.columns if col.endswith("_missing")]

    groups = []
    for col in CURRENT_8_FEATURES:
        groups.append((col, "current_8_baseline", "candidate_input", "Current 8-feature baseline input."))
    for col in TIME_USE_RAW_DAILY_FEATURES:
        groups.append((col, "raw_daily_time_use", "candidate_input", "Raw daily internet-use detail. Test separately from aggregate sums."))
    for col in TIME_USE_CONTINUOUS_FEATURES + ["Weekly_Internet_time2", "Internet_use"]:
        groups.append((col, "expanded_time_use", "candidate_input", "Expanded time or internet-use candidate."))
    for col in TIME_USE_ORIGINAL_CODED_FEATURES:
        groups.append((col, "time_use_original_coded", "excluded_by_default", "Original coded version. Prefer continuous _R version."))
    for col in RSES_ITEMS:
        groups.append((col, "RSES_item_level", "candidate_input", "Individual RSES item. Test separately from RSES_sum."))
    for col in CESD_ITEMS:
        groups.append((col, "CESD_item_level", "candidate_input", "Individual CESD item. Test separately from CESD_sum."))
    for col in engineered_time:
        groups.append((col, "engineered_time_use", "candidate_input", "Engineered non-target time-use feature."))
    for col in engineered_psychosocial:
        groups.append((col, "engineered_psychosocial", "candidate_input", "Engineered non-target psychosocial summary."))
    for col in engineered_interactions:
        groups.append((col, "engineered_interaction", "candidate_input", "Domain interaction feature linking use patterns with psychosocial indicators."))
    for col in missing_indicators:
        groups.append((col, "missingness_indicator", "optional_candidate_input", "Missingness indicator for sensitivity testing."))
    groups.append(("source_row_id", "identifier", "never_input", "Raw row identifier for traceability and split checking. Exclude from model inputs."))
    for col in BSMAS_ITEMS + TARGET_COLUMNS:
        groups.append((col, "target_definition", "never_input", "Target-defining item or generated target. Exclude from model inputs."))
    for col in DUPLICATE_AGGREGATES_EXCLUDED_BY_DEFAULT + SURVEY_METADATA:
        if col in modeling_df.columns:
            groups.append((col, "metadata_or_duplicate", "excluded_by_default", "Not used as normal model input by default."))

    dictionary = pd.DataFrame(groups, columns=["column_name", "feature_group", "model_role", "note"])
    dictionary = dictionary.drop_duplicates(subset=["column_name", "feature_group", "model_role"]).sort_values(
        ["model_role", "feature_group", "column_name"]
    )
    return dictionary


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_path = project_root / "data" / "raw" / "SNSdatasetENG_161217.sav"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    expanded_dir = processed_dir / "expanded"
    expanded_dir.mkdir(parents=True, exist_ok=True)

    df, meta = pyreadstat.read_sav(raw_path)
    required = (
        BSMAS_ITEMS
        + CURRENT_8_FEATURES
        + TIME_USE_RAW_DAILY_FEATURES
        + TIME_USE_CONTINUOUS_FEATURES
        + TIME_USE_ORIGINAL_CODED_FEATURES
        + ["Weekly_Internet_time2", "Internet_use"]
        + RSES_ITEMS
        + CESD_ITEMS
        + DUPLICATE_AGGREGATES_EXCLUDED_BY_DEFAULT
        + SURVEY_METADATA
    )
    require_columns(df, required)

    selected_columns = list(dict.fromkeys(required))
    modeling_df = df[selected_columns].copy()
    modeling_df.insert(0, "source_row_id", df.index.astype(int))

    modeling_df["bsmas_total"] = modeling_df[BSMAS_ITEMS].sum(axis=1, min_count=6)
    modeling_df["target_at_risk"] = (modeling_df["bsmas_total"] >= 19).astype(float)
    modeling_df.loc[modeling_df["bsmas_total"].isna(), "target_at_risk"] = np.nan

    modeling_df = add_engineered_features(modeling_df)

    all_rows_path = expanded_dir / "modeling_dataset_expanded_all_rows.csv"
    usable_rows_path = expanded_dir / "modeling_dataset_expanded_usable_rows.csv"
    missing_summary_path = expanded_dir / "expanded_missing_summary.csv"
    target_distribution_path = expanded_dir / "expanded_target_distribution.csv"
    feature_dictionary_path = expanded_dir / "expanded_feature_dictionary.csv"
    metadata_path = expanded_dir / "expanded_dataset_metadata.json"

    modeling_df.to_csv(all_rows_path, index=False)
    usable_df = modeling_df.dropna(subset=["target_at_risk"]).copy()
    usable_df.to_csv(usable_rows_path, index=False)

    missing_summary = (
        modeling_df.isna()
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "column_name", 0: "missing_count"})
    )
    missing_summary["missing_pct"] = missing_summary["missing_count"] / len(modeling_df)
    missing_summary.to_csv(missing_summary_path, index=False)

    target_distribution = (
        usable_df["target_at_risk"]
        .value_counts(dropna=False)
        .sort_index()
        .reset_index()
        .rename(columns={"index": "target_at_risk", "target_at_risk": "count"})
    )

    if list(target_distribution.columns) != ["target_at_risk", "count"]:
        target_distribution.columns = ["target_at_risk", "count"]
    target_distribution.to_csv(target_distribution_path, index=False)

    feature_dictionary = build_feature_dictionary(modeling_df)
    feature_dictionary.to_csv(feature_dictionary_path, index=False)

    never_input = BSMAS_ITEMS + TARGET_COLUMNS
    candidate_input_columns = feature_dictionary[feature_dictionary["model_role"].isin(["candidate_input", "optional_candidate_input"])]
    metadata = {
        "raw_path": str(raw_path),
        "all_rows_shape": [int(modeling_df.shape[0]), int(modeling_df.shape[1])],
        "usable_rows_shape": [int(usable_df.shape[0]), int(usable_df.shape[1])],
        "target_rule": "target_at_risk = 1 if bsmas_total >= 19 else 0, with bsmas_total requiring all six BSMAS items",
        "never_input_columns": never_input,
        "current_8_features": CURRENT_8_FEATURES,
        "candidate_input_column_count": int(candidate_input_columns["column_name"].nunique()),
        "outputs": {
            "all_rows": str(all_rows_path),
            "usable_rows": str(usable_rows_path),
            "missing_summary": str(missing_summary_path),
            "target_distribution": str(target_distribution_path),
            "feature_dictionary": str(feature_dictionary_path),
        },
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Expanded modelling dataset created.")
    print(f"All rows: {modeling_df.shape}")
    print(f"Usable rows: {usable_df.shape}")
    print(f"Candidate input columns: {metadata['candidate_input_column_count']}")
    print(f"Saved to: {expanded_dir}")
    print("Target distribution:")
    print(usable_df["target_at_risk"].value_counts().sort_index())


if __name__ == "__main__":
    main()
