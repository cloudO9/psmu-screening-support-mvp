from pathlib import Path
import pandas as pd
import pyreadstat


def main():

    project_root = Path(__file__).resolve().parents[2]


    data_path = project_root / "data" / "raw" / "SNSdatasetENG_161217.sav"


    output_dir = project_root / "outputs" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from: {data_path}")


    df, meta = pyreadstat.read_sav(data_path)

    print("\nDataset loaded successfully.")
    print(f"Shape: {df.shape}")

    print("\nFirst 20 columns:")
    print(df.columns[:20].tolist())

    print("\nAll column names:")
    for col in df.columns:
        print(col)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values per column:")
    print(df.isna().sum().sort_values(ascending=False))


    pd.DataFrame({
        "column_name": df.columns,
        "dtype": [str(df[col].dtype) for col in df.columns],
        "missing_count": [df[col].isna().sum() for col in df.columns]
    }).to_csv(output_dir / "raw_dataset_column_summary.csv", index=False)

    pd.DataFrame({
        "column_name": df.columns
    }).to_csv(output_dir / "raw_dataset_column_names.csv", index=False)

    print("\nSaved:")
    print(output_dir / "raw_dataset_column_summary.csv")
    print(output_dir / "raw_dataset_column_names.csv")


if __name__ == "__main__":
    main()