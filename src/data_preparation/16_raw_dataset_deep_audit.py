











from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat


BSMAS_ITEMS = ["FB1", "FB2", "FB3", "FB4", "FB5", "FB6"]
CURRENT_FEATURES = [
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
TIME_CURRENT_AGGREGATES = ["C37_weekday_sum", "C37_weekend_sum", "Weekly_SNS_time2", "SNS_use"]
TIME_RAW_DAILY = [f"C37.{i}" for i in range(1, 9)]
TIME_TYPICAL_ORIGINAL = ["C38a", "C38b"]
TIME_TYPICAL_CONTINUOUS = ["C38a_R", "C38b_R"]
TIME_ADDITIONAL = ["C39a", "C40a", "Weekly_Internet_time2", "Internet_use"]
RSES_ITEMS = ["RSES1", "RSES2", "RSES3", "RSES4", "RSES5", "RSES6", "RSES7", "RSES8", "RSES9", "RSES10"]
CESD_ITEMS = ["CESD1", "CESD2", "CESD3", "CESD4", "CESD5", "CESD6"]
DUPLICATE_AGGREGATES = ["RSES_avg", "CESD_avg"]
SURVEY_METADATA = ["weight1", "weight2", "filter_$"]
GENERATED_COLUMNS = ["bsmas_total", "target_at_risk"]


def safe_numeric_summary(series: pd.Series) -> dict[str, Any]:

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == 0:
        return {"min": np.nan, "max": np.nan, "mean": np.nan, "std": np.nan}
    return {
        "min": float(numeric.min()),
        "max": float(numeric.max()),
        "mean": float(numeric.mean()),
        "std": float(numeric.std(ddof=1)) if numeric.notna().sum() > 1 else 0.0,
    }


def classify_column(column: str) -> dict[str, str]:

    if column in BSMAS_ITEMS:
        return {
            "feature_group": "target_definition",
            "role": "target_defining_item",
            "recommended_action": "exclude_from_features",
            "reason": "BSMAS items are used to create bsmas_total and target_at_risk. Using them as inputs would cause target leakage.",
        }
    if column in DEMOGRAPHIC_FEATURES:
        return {
            "feature_group": "demographic",
            "role": "current_or_candidate_feature",
            "recommended_action": "keep_as_candidate",
            "reason": "Demographic variable already used or suitable for subgroup analysis. Use carefully and evaluate subgroup performance.",
        }
    if column in TIME_CURRENT_AGGREGATES:
        return {
            "feature_group": "time_use_current_aggregate",
            "role": "current_feature",
            "recommended_action": "keep_as_baseline_feature",
            "reason": "Already part of the 8-feature baseline. Retain for baseline and comparison.",
        }
    if column in TIME_RAW_DAILY:
        return {
            "feature_group": "time_use_raw_daily",
            "role": "candidate_feature",
            "recommended_action": "test_in_raw_time_feature_set_only",
            "reason": "Daily internet-use detail may add pattern information. Avoid blindly combining all daily values with their sums in the compact final model.",
        }
    if column in TIME_TYPICAL_CONTINUOUS:
        return {
            "feature_group": "time_use_continuous",
            "role": "candidate_feature",
            "recommended_action": "keep_as_candidate",
            "reason": "Continuous weekday or weekend internet-use measure. Useful for richer time-use engineering.",
        }
    if column in TIME_TYPICAL_ORIGINAL:
        return {
            "feature_group": "time_use_original_coded",
            "role": "candidate_or_duplicate",
            "recommended_action": "usually_exclude_if_R_version_used",
            "reason": "Original coded time-use measure. Prefer the continuous _R version unless an audit shows the coded version adds information.",
        }
    if column in TIME_ADDITIONAL:
        return {
            "feature_group": "time_use_additional",
            "role": "candidate_feature",
            "recommended_action": "keep_as_candidate",
            "reason": "Additional internet or SNS use variable suitable for expanded time-use experiments.",
        }
    if column in RSES_ITEMS:
        return {
            "feature_group": "psychosocial_RSES_item",
            "role": "candidate_feature",
            "recommended_action": "test_in_item_level_or_selected_item_feature_set",
            "reason": "Self-esteem item. Test item-level detail separately from RSES_sum to avoid double representation.",
        }
    if column in CESD_ITEMS:
        return {
            "feature_group": "psychosocial_CESD_item",
            "role": "candidate_feature",
            "recommended_action": "test_in_item_level_or_selected_item_feature_set",
            "reason": "Depressive symptom item. Test item-level detail separately from CESD_sum to avoid double representation.",
        }
    if column == "RSES_sum":
        return {
            "feature_group": "psychosocial_current_aggregate",
            "role": "current_feature",
            "recommended_action": "keep_as_baseline_feature",
            "reason": "Current aggregate self-esteem feature. Do not automatically combine with all RSES items in the final compact model.",
        }
    if column == "CESD_sum":
        return {
            "feature_group": "psychosocial_current_aggregate",
            "role": "current_feature",
            "recommended_action": "keep_as_baseline_feature",
            "reason": "Current aggregate depressive-symptom feature. Do not automatically combine with all CESD items in the final compact model.",
        }
    if column in DUPLICATE_AGGREGATES:
        return {
            "feature_group": "duplicate_aggregate",
            "role": "duplicate_or_redundant_feature",
            "recommended_action": "exclude_by_default",
            "reason": "Average version duplicates the corresponding sum scale. Keep out unless there is a specific modelling reason.",
        }
    if column in SURVEY_METADATA:
        return {
            "feature_group": "survey_metadata",
            "role": "metadata_or_weight",
            "recommended_action": "exclude_from_model_features",
            "reason": "Survey weight or filter variable. Useful for documentation or sensitivity checks, not a normal questionnaire input feature.",
        }
    return {
        "feature_group": "unclassified",
        "role": "needs_manual_review",
        "recommended_action": "manual_review_required",
        "reason": "Column was not recognised by the audit rules. Inspect before using.",
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_path = project_root / "data" / "raw" / "SNSdatasetENG_161217.sav"
    output_dir = project_root / "outputs" / "tables" / "expanded_feature_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    df, meta = pyreadstat.read_sav(raw_path)
    labels = getattr(meta, "column_names_to_labels", {}) or {}

    rows = []
    for col in df.columns:
        classification = classify_column(col)
        summary = safe_numeric_summary(df[col])
        rows.append(
            {
                "column_name": col,
                "column_label": labels.get(col, ""),
                "dtype": str(df[col].dtype),
                "missing_count": int(df[col].isna().sum()),
                "missing_pct": float(df[col].isna().mean()),
                "unique_count": int(df[col].nunique(dropna=True)),
                **summary,
                **classification,
            }
        )

    inventory = pd.DataFrame(rows)
    inventory.to_csv(output_dir / "01_raw_column_inventory.csv", index=False)

    missingness = inventory[
        ["column_name", "column_label", "missing_count", "missing_pct", "feature_group", "recommended_action"]
    ].sort_values(["missing_count", "column_name"], ascending=[False, True])
    missingness.to_csv(output_dir / "02_missingness_by_column.csv", index=False)

    safety_table = inventory[
        [
            "column_name",
            "column_label",
            "feature_group",
            "role",
            "recommended_action",
            "reason",
            "missing_count",
            "missing_pct",
            "unique_count",
            "min",
            "max",
            "mean",
            "std",
        ]
    ].copy()
    safety_table.to_csv(output_dir / "03_candidate_feature_safety_table.csv", index=False)

    excluded_actions = {
        "exclude_from_features",
        "usually_exclude_if_R_version_used",
        "exclude_by_default",
        "exclude_from_model_features",
    }
    excluded = safety_table[safety_table["recommended_action"].isin(excluded_actions)].copy()
    excluded.to_csv(output_dir / "04_excluded_columns_reason_table.csv", index=False)


    bsmas_total = df[BSMAS_ITEMS].sum(axis=1, min_count=6)
    target = np.where(bsmas_total >= 19, 1, 0).astype(float)
    target[pd.isna(bsmas_total)] = np.nan

    target_check = pd.DataFrame(
        {
            "metric": [
                "raw_rows",
                "raw_columns",
                "rows_with_valid_bsmas_total",
                "rows_missing_bsmas_total",
                "not_at_risk_count",
                "at_risk_count",
                "at_risk_pct_usable",
            ],
            "value": [
                df.shape[0],
                df.shape[1],
                int(pd.Series(bsmas_total).notna().sum()),
                int(pd.Series(bsmas_total).isna().sum()),
                int(pd.Series(target).eq(0).sum()),
                int(pd.Series(target).eq(1).sum()),
                float(pd.Series(target).eq(1).sum() / pd.Series(target).notna().sum()),
            ],
        }
    )
    target_check.to_csv(output_dir / "05_target_creation_audit.csv", index=False)

    group_summary = (
        inventory.groupby(["feature_group", "recommended_action"], dropna=False)
        .size()
        .reset_index(name="column_count")
        .sort_values(["feature_group", "recommended_action"])
    )
    group_summary.to_csv(output_dir / "06_feature_group_summary.csv", index=False)

    candidate_table = safety_table[
        safety_table["recommended_action"].isin(
            [
                "keep_as_candidate",
                "keep_as_baseline_feature",
                "test_in_raw_time_feature_set_only",
                "test_in_item_level_or_selected_item_feature_set",
            ]
        )
    ].copy()
    candidate_table.to_csv(output_dir / "07_safe_candidate_features_for_next_step.csv", index=False)

    summary_lines = [
        "Expanded feature audit summary",
        "==============================",
        f"Raw dataset path: {raw_path}",
        f"Raw shape: {df.shape[0]} rows x {df.shape[1]} columns",
        f"Valid BSMAS target rows: {int(pd.Series(bsmas_total).notna().sum())}",
        f"At-risk count: {int(pd.Series(target).eq(1).sum())}",
        f"Not-at-risk count: {int(pd.Series(target).eq(0).sum())}",
        f"At-risk percentage among usable rows: {float(pd.Series(target).eq(1).sum() / pd.Series(target).notna().sum()):.4%}",
        "",
        "Safety decisions:",
        "- FB1 to FB6 are target-defining BSMAS items and must not be used as input features.",
        "- RSES_sum and CESD_sum are safe current aggregate features, but should not be blindly combined with all individual scale items in a compact final model.",
        "- C37_weekday_sum and C37_weekend_sum are aggregate time-use features. Daily C37 variables should be tested separately or used for engineered features.",
        "- RSES_avg and CESD_avg duplicate the corresponding sums and are excluded by default.",
        "- weight1, weight2, and filter_$ are survey metadata or filter variables and are excluded from model features by default.",
        "",
        "Generated files:",
    ]
    for path in sorted(output_dir.glob("*.csv")):
        summary_lines.append(f"- {path.name}")

    summary_path = output_dir / "08_raw_audit_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    metadata = {
        "raw_path": str(raw_path),
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "bsmas_items": BSMAS_ITEMS,
        "current_features": CURRENT_FEATURES,
        "generated_outputs": [str(p) for p in sorted(output_dir.glob("*.csv"))] + [str(summary_path)],
    }
    with open(output_dir / "09_raw_audit_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Raw dataset deep audit complete.")
    print(f"Output folder: {output_dir}")
    print(f"Raw shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Safe candidate rows written: {candidate_table.shape[0]}")


if __name__ == "__main__":
    main()
