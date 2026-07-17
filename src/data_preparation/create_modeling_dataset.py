from pathlib import Path
import pandas as pd
import pyreadstat


def main():
    project_root = Path(__file__).resolve().parents[2]

    raw_path = project_root / "data" / "raw" / "SNSdatasetENG_161217.sav"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw dataset from: {raw_path}")
    df, meta = pyreadstat.read_sav(raw_path)


    bsmas_items = ["FB1", "FB2", "FB3", "FB4", "FB5", "FB6"]


    time_features = [
        "C37_weekday_sum",
        "C37_weekend_sum",
        "Weekly_SNS_time2",
        "SNS_use"
    ]

    psychosocial_features = [
        "Age",
        "Gender",
        "RSES_sum",
        "CESD_sum"
    ]

    combined_features = time_features + psychosocial_features

    selected_columns = combined_features + bsmas_items


    modeling_df = df[selected_columns].copy()


    modeling_df["bsmas_total"] = modeling_df[bsmas_items].sum(axis=1, min_count=6)


    modeling_df["target_at_risk"] = (modeling_df["bsmas_total"] >= 19).astype("float")


    modeling_df.loc[modeling_df["bsmas_total"].isna(), "target_at_risk"] = pd.NA


    all_rows_path = processed_dir / "modeling_dataset_all_rows.csv"
    modeling_df.to_csv(all_rows_path, index=False)


    usable_df = modeling_df.dropna(subset=["target_at_risk"]).copy()
    usable_rows_path = processed_dir / "modeling_dataset_usable_rows.csv"
    usable_df.to_csv(usable_rows_path, index=False)


    missing_summary = modeling_df.isna().sum().sort_values(ascending=False).reset_index()
    missing_summary.columns = ["column_name", "missing_count"]
    missing_summary_path = processed_dir / "modeling_missing_summary.csv"
    missing_summary.to_csv(missing_summary_path, index=False)


    target_distribution = (
        usable_df["target_at_risk"]
        .value_counts(dropna=False)
        .sort_index()
        .reset_index()
    )
    target_distribution.columns = ["target_at_risk", "count"]
    target_distribution_path = processed_dir / "target_distribution.csv"
    target_distribution.to_csv(target_distribution_path, index=False)

    print("\nDone.")
    print(f"All rows dataset saved to: {all_rows_path}")
    print(f"Usable rows dataset saved to: {usable_rows_path}")
    print(f"Missing summary saved to: {missing_summary_path}")
    print(f"Target distribution saved to: {target_distribution_path}")

    print("\nDataset shapes:")
    print(f"All rows: {modeling_df.shape}")
    print(f"Usable rows: {usable_df.shape}")

    print("\nTarget distribution (usable rows):")
    print(usable_df["target_at_risk"].value_counts().sort_index())

    print("\nMissing values in selected columns:")
    print(modeling_df.isna().sum().sort_values(ascending=False))


if __name__ == "__main__":
    main()