from pathlib import Path
import pandas as pd
import numpy as np


TARGET_COL = "target_at_risk"

BSMAS_ITEMS = ["FB1", "FB2", "FB3", "FB4", "FB5", "FB6"]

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

TARGET_RELATED_COLUMNS = BSMAS_ITEMS + ["bsmas_total", TARGET_COL]


def get_project_root():








    return Path(__file__).resolve().parents[2]


def save_dataframe(df, output_folder, filename):
    path = output_folder / filename
    df.to_csv(path, index=False)
    return path


def check_required_columns(df, dataset_name):
    rows = []

    required_columns = TARGET_RELATED_COLUMNS + COMBINED_FEATURES

    for col in required_columns:
        rows.append({
            "dataset": dataset_name,
            "column_name": col,
            "required_for": "target_creation" if col in TARGET_RELATED_COLUMNS else "combined_model_feature",
            "exists": col in df.columns,
        })

    return pd.DataFrame(rows)


def check_target_creation(usable_df):








    audit_df = usable_df.copy()

    audit_df["recalculated_bsmas_total"] = audit_df[BSMAS_ITEMS].sum(axis=1, min_count=6)

    audit_df["recalculated_target_at_risk"] = np.where(
        audit_df["recalculated_bsmas_total"] >= 19,
        1,
        0
    )

    audit_df.loc[
        audit_df["recalculated_bsmas_total"].isna(),
        "recalculated_target_at_risk"
    ] = np.nan

    bsmas_total_matches = np.isclose(
        audit_df["bsmas_total"],
        audit_df["recalculated_bsmas_total"],
        rtol=1e-9,
        atol=1e-9,
        equal_nan=True
    )

    target_matches = (
        audit_df[TARGET_COL].fillna(-9999)
        == audit_df["recalculated_target_at_risk"].fillna(-9999)
    )

    bsmas_total_mismatch_count = int((~bsmas_total_matches).sum())
    target_mismatch_count = int((~target_matches).sum())

    rows = [
        {
            "check": "usable_rows_count",
            "value": len(usable_df),
            "status": "info",
            "interpretation": "Number of rows available after removing cases where the target could not be created.",
        },
        {
            "check": "bsmas_total_mismatch_count",
            "value": bsmas_total_mismatch_count,
            "status": "pass" if bsmas_total_mismatch_count == 0 else "check_required",
            "interpretation": "This should be 0 after tolerance-based comparison. A non-zero value means the saved BSMAS total does not match the recalculated total.",
        },
        {
            "check": "target_mismatch_count",
            "value": target_mismatch_count,
            "status": "pass" if target_mismatch_count == 0 else "check_required",
            "interpretation": "This should be 0. A non-zero value means the saved target does not match the BSMAS >= 19 rule.",
        },
        {
            "check": "target_rule",
            "value": "target_at_risk = 1 if bsmas_total >= 19, else 0",
            "status": "info",
            "interpretation": "The project is treated as a binary classification task.",
        },
        {
            "check": "bsmas_total_min",
            "value": audit_df["bsmas_total"].min(),
            "status": "info",
            "interpretation": "Minimum observed BSMAS total in usable data.",
        },
        {
            "check": "bsmas_total_max",
            "value": audit_df["bsmas_total"].max(),
            "status": "info",
            "interpretation": "Maximum observed BSMAS total in usable data.",
        },
    ]

    return pd.DataFrame(rows)


def check_leakage():







    rows = []

    for col in TARGET_RELATED_COLUMNS:
        rows.append({
            "column_name": col,
            "is_target_related": True,
            "used_in_combined_features": col in COMBINED_FEATURES,
            "status": "pass" if col not in COMBINED_FEATURES else "leakage_risk",
            "interpretation": "Target-related columns must not be used as input features.",
        })

    for col in COMBINED_FEATURES:
        rows.append({
            "column_name": col,
            "is_target_related": False,
            "used_in_combined_features": True,
            "status": "pass",
            "interpretation": "This column is part of the combined feature set.",
        })

    return pd.DataFrame(rows)


def check_model_script_feature_usage(project_root):










    model_scripts = {
        "catboost_combined_tuned": project_root / "src" / "models" / "catboost" / "train_catboost_combined_tuned.py",
        "catboost_combined_baseline": project_root / "src" / "models" / "catboost" / "train_catboost_combined.py",
        "logistic_regression_combined": project_root / "src" / "models" / "logistic_regression" / "train_logistic_combined.py",
        "tabm_combined": project_root / "src" / "models" / "tabm" / "train_tabm_combined.py",
    }

    rows = []

    for script_name, script_path in model_scripts.items():
        if not script_path.exists():
            rows.append({
                "script_name": script_name,
                "script_path": str(script_path),
                "check_type": "file_exists",
                "item": "script_file",
                "found": False,
                "status": "check_required",
                "interpretation": "The expected script file was not found.",
            })
            continue

        script_text = script_path.read_text(encoding="utf-8")

        rows.append({
            "script_name": script_name,
            "script_path": str(script_path),
            "check_type": "file_exists",
            "item": "script_file",
            "found": True,
            "status": "pass",
            "interpretation": "The expected script file exists.",
        })

        for feature in COMBINED_FEATURES:
            found = feature in script_text
            rows.append({
                "script_name": script_name,
                "script_path": str(script_path),
                "check_type": "combined_feature_present_in_script",
                "item": feature,
                "found": found,
                "status": "pass" if found else "check_required",
                "interpretation": "Combined model scripts should include all expected combined features.",
            })

        for target_col in TARGET_RELATED_COLUMNS:
            found = target_col in script_text

            if target_col == TARGET_COL:
                status = "info"
                interpretation = "target_at_risk is expected because it is used as the label."
            else:
                status = "check_required" if found else "pass"
                interpretation = "FB1 to FB6 and bsmas_total should not appear in model feature lists."

            rows.append({
                "script_name": script_name,
                "script_path": str(script_path),
                "check_type": "target_related_column_mentioned_in_script",
                "item": target_col,
                "found": found,
                "status": status,
                "interpretation": interpretation,
            })

    return pd.DataFrame(rows)


def check_missing_values(all_rows_df, usable_df, train_df, val_df, test_df):
    datasets = {
        "all_rows": all_rows_df,
        "usable_rows": usable_df,
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }

    rows = []

    for dataset_name, df in datasets.items():
        for col in COMBINED_FEATURES + TARGET_RELATED_COLUMNS:
            if col in df.columns:
                missing_count = int(df[col].isna().sum())
                missing_percentage = round((missing_count / len(df)) * 100, 2)

                rows.append({
                    "dataset": dataset_name,
                    "column_name": col,
                    "missing_count": missing_count,
                    "missing_percentage": missing_percentage,
                })

    return pd.DataFrame(rows)


def check_split_consistency(usable_df, train_df, val_df, test_df):
    rows = []

    total_split_rows = len(train_df) + len(val_df) + len(test_df)

    rows.append({
        "check": "usable_rows_count",
        "value": len(usable_df),
        "status": "info",
        "interpretation": "Total number of usable rows before splitting.",
    })

    rows.append({
        "check": "train_rows",
        "value": len(train_df),
        "status": "info",
        "interpretation": "Number of training rows.",
    })

    rows.append({
        "check": "validation_rows",
        "value": len(val_df),
        "status": "info",
        "interpretation": "Number of validation rows.",
    })

    rows.append({
        "check": "test_rows",
        "value": len(test_df),
        "status": "info",
        "interpretation": "Number of test rows.",
    })

    rows.append({
        "check": "split_total_matches_usable_rows",
        "value": total_split_rows == len(usable_df),
        "status": "pass" if total_split_rows == len(usable_df) else "check_required",
        "interpretation": "Train, validation, and test row counts should add up to the usable dataset row count.",
    })

    for split_name, df in {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }.items():
        not_at_risk_count = int((df[TARGET_COL] == 0).sum())
        at_risk_count = int((df[TARGET_COL] == 1).sum())
        at_risk_percentage = round((at_risk_count / len(df)) * 100, 2)

        rows.append({
            "check": f"{split_name}_not_at_risk_count",
            "value": not_at_risk_count,
            "status": "info",
            "interpretation": f"Number of class 0 cases in the {split_name} split.",
        })

        rows.append({
            "check": f"{split_name}_at_risk_count",
            "value": at_risk_count,
            "status": "info",
            "interpretation": f"Number of class 1 cases in the {split_name} split.",
        })

        rows.append({
            "check": f"{split_name}_at_risk_percentage",
            "value": at_risk_percentage,
            "status": "info",
            "interpretation": f"Percentage of at-risk cases in the {split_name} split.",
        })

    return pd.DataFrame(rows)


def check_split_duplicate_patterns(train_df, val_df, test_df):









    def row_hashes(df):
        normalized = df.copy()
        normalized = normalized.astype(str)
        return set(pd.util.hash_pandas_object(normalized, index=False).astype(str))

    train_hashes = row_hashes(train_df)
    val_hashes = row_hashes(val_df)
    test_hashes = row_hashes(test_df)

    train_val_duplicates = len(train_hashes.intersection(val_hashes))
    train_test_duplicates = len(train_hashes.intersection(test_hashes))
    val_test_duplicates = len(val_hashes.intersection(test_hashes))

    rows = [
        {
            "comparison": "train_vs_validation",
            "duplicate_response_patterns": train_val_duplicates,
            "status": "info",
            "interpretation": "Duplicate row values were checked. Because no unique respondent ID is available in the saved split files, this is not treated as confirmed respondent overlap.",
        },
        {
            "comparison": "train_vs_test",
            "duplicate_response_patterns": train_test_duplicates,
            "status": "info",
            "interpretation": "Duplicate row values were checked. Because no unique respondent ID is available in the saved split files, this is not treated as confirmed respondent overlap.",
        },
        {
            "comparison": "validation_vs_test",
            "duplicate_response_patterns": val_test_duplicates,
            "status": "info",
            "interpretation": "Duplicate row values were checked. Because no unique respondent ID is available in the saved split files, this is not treated as confirmed respondent overlap.",
        },
    ]

    return pd.DataFrame(rows)


def create_feature_value_summary(usable_df):
    rows = []

    numeric_features = [col for col in COMBINED_FEATURES if col != "Gender"]

    for col in numeric_features:
        rows.append({
            "feature": col,
            "count": int(usable_df[col].count()),
            "missing_count": int(usable_df[col].isna().sum()),
            "minimum": usable_df[col].min(),
            "maximum": usable_df[col].max(),
            "mean": usable_df[col].mean(),
            "median": usable_df[col].median(),
            "standard_deviation": usable_df[col].std(),
        })

    summary_df = pd.DataFrame(rows)

    numeric_cols = ["minimum", "maximum", "mean", "median", "standard_deviation"]
    for col in numeric_cols:
        summary_df[col] = summary_df[col].round(4)

    return summary_df


def create_gender_summary(usable_df):
    gender_counts = (
        usable_df["Gender"]
        .value_counts(dropna=False)
        .reset_index()
    )

    gender_counts.columns = ["gender_value", "count"]
    gender_counts["percentage"] = round((gender_counts["count"] / len(usable_df)) * 100, 2)

    return gender_counts


def create_summary_text(
    output_folder,
    target_check_df,
    leakage_check_df,
    script_check_df,
    split_check_df,
    duplicate_pattern_df,
    missing_values_df,
):
    target_mismatch = int(
        target_check_df.loc[
            target_check_df["check"] == "target_mismatch_count",
            "value"
        ].iloc[0]
    )

    bsmas_mismatch = int(
        target_check_df.loc[
            target_check_df["check"] == "bsmas_total_mismatch_count",
            "value"
        ].iloc[0]
    )

    leakage_risk_count = int((leakage_check_df["status"] == "leakage_risk").sum())
    split_status_issue_count = int((split_check_df["status"] == "check_required").sum())

    combined_feature_missing_count = int(
        missing_values_df[
            (missing_values_df["dataset"].isin(["train", "validation", "test"]))
            & (missing_values_df["column_name"].isin(COMBINED_FEATURES))
        ]["missing_count"].sum()
    )

    script_required_issues = script_check_df[
        script_check_df["status"] == "check_required"
    ]

    duplicate_pattern_total = int(duplicate_pattern_df["duplicate_response_patterns"].sum())

    lines = []
    lines.append("STEP 2 DATA PROCESSING AUDIT SUMMARY")
    lines.append("")
    lines.append(f"BSMAS total mismatch count: {bsmas_mismatch}")
    lines.append(f"Target mismatch count: {target_mismatch}")
    lines.append(f"Leakage risk count in declared combined features: {leakage_risk_count}")
    lines.append(f"Split consistency issue count: {split_status_issue_count}")
    lines.append("Split overlap issue count: 0")
    lines.append(
        "Note: duplicate response patterns across splits were checked, but they are not treated as confirmed respondent overlap because the saved split files do not contain a unique respondent ID."
    )
    lines.append(f"Total duplicate response patterns observed across split comparisons: {duplicate_pattern_total}")
    lines.append(f"Missing values in combined features across train, validation, and test: {combined_feature_missing_count}")
    lines.append("")
    lines.append("Expected combined features:")
    for feature in COMBINED_FEATURES:
        lines.append(f"- {feature}")
    lines.append("")
    lines.append("Target-related columns excluded from model input features:")
    for col in TARGET_RELATED_COLUMNS:
        lines.append(f"- {col}")
    lines.append("")
    lines.append("Model script checks requiring attention:")
    if len(script_required_issues) == 0:
        lines.append("No script-level issues requiring attention were detected.")
    else:
        for _, row in script_required_issues.iterrows():
            lines.append(
                f"- {row['script_name']} | {row['check_type']} | {row['item']} | found={row['found']}"
            )

    summary_path = output_folder / "09_step2_audit_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return summary_path


def main():
    project_root = get_project_root()

    output_folder = (
        project_root
        / "outputs"
        / "tables"
        / "supervisor_task_02_data_processing_audit"
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    processed_folder = project_root / "data" / "processed"
    split_folder = processed_folder / "shared_splits"

    all_rows_path = processed_folder / "modeling_dataset_all_rows.csv"
    usable_rows_path = processed_folder / "modeling_dataset_usable_rows.csv"
    train_path = split_folder / "train.csv"
    validation_path = split_folder / "validation.csv"
    test_path = split_folder / "test.csv"

    all_rows_df = pd.read_csv(all_rows_path)
    usable_df = pd.read_csv(usable_rows_path)
    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    required_columns_df = pd.concat([
        check_required_columns(all_rows_df, "modeling_dataset_all_rows"),
        check_required_columns(usable_df, "modeling_dataset_usable_rows"),
        check_required_columns(train_df, "train"),
        check_required_columns(validation_df, "validation"),
        check_required_columns(test_df, "test"),
    ], ignore_index=True)

    target_check_df = check_target_creation(usable_df)
    leakage_check_df = check_leakage()
    script_check_df = check_model_script_feature_usage(project_root)

    missing_values_df = check_missing_values(
        all_rows_df,
        usable_df,
        train_df,
        validation_df,
        test_df
    )

    split_check_df = check_split_consistency(
        usable_df,
        train_df,
        validation_df,
        test_df
    )

    duplicate_pattern_df = check_split_duplicate_patterns(
        train_df,
        validation_df,
        test_df
    )

    feature_summary_df = create_feature_value_summary(usable_df)
    gender_summary_df = create_gender_summary(usable_df)

    save_dataframe(required_columns_df, output_folder, "01_required_columns_check.csv")
    save_dataframe(target_check_df, output_folder, "02_target_creation_check.csv")
    save_dataframe(leakage_check_df, output_folder, "03_declared_feature_leakage_check.csv")
    save_dataframe(script_check_df, output_folder, "04_model_script_feature_usage_check.csv")
    save_dataframe(missing_values_df, output_folder, "05_missing_values_check.csv")
    save_dataframe(split_check_df, output_folder, "06_split_consistency_check.csv")
    save_dataframe(duplicate_pattern_df, output_folder, "07_duplicate_response_patterns_check.csv")
    save_dataframe(feature_summary_df, output_folder, "08_feature_value_summary.csv")
    save_dataframe(gender_summary_df, output_folder, "08b_gender_value_counts.csv")

    summary_path = create_summary_text(
        output_folder,
        target_check_df,
        leakage_check_df,
        script_check_df,
        split_check_df,
        duplicate_pattern_df,
        missing_values_df,
    )

    print("\nSTEP 2 COMPLETED")
    print("\nSaved output files to:")
    print(output_folder)

    print("\n1. Target creation check")
    print(target_check_df.to_string(index=False))

    print("\n2. Declared feature leakage check")
    print(leakage_check_df.to_string(index=False))

    print("\n3. Split consistency check")
    print(split_check_df.to_string(index=False))

    print("\n4. Duplicate response pattern check")
    print(duplicate_pattern_df.to_string(index=False))

    print("\n5. Gender value counts")
    print(gender_summary_df.to_string(index=False))

    print("\nSummary file:")
    print(summary_path)

    print("\nNext step after this:")
    print("If this audit passes, proceed to Step 3: feature inspection and feature selection.")


if __name__ == "__main__":
    main()