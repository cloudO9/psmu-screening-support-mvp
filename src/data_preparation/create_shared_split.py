from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    project_root = Path(__file__).resolve().parents[2]

    input_path = project_root / "data" / "processed" / "modeling_dataset_usable_rows.csv"
    output_dir = project_root / "data" / "processed" / "shared_splits"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading usable modeling dataset from: {input_path}")
    df = pd.read_csv(input_path)


    target_col = "target_at_risk"


    train_df, temp_df = train_test_split(
        df,
        test_size=0.36,
        stratify=df[target_col],
        random_state=42
    )


    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5555555556,
        stratify=temp_df[target_col],
        random_state=42
    )


    train_path = output_dir / "train.csv"
    val_path = output_dir / "validation.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("\nSaved split files:")
    print(train_path)
    print(val_path)
    print(test_path)

    print("\nShapes:")
    print(f"Train: {train_df.shape}")
    print(f"Validation: {val_df.shape}")
    print(f"Test: {test_df.shape}")

    print("\nTarget distribution:")
    print("\nTrain:")
    print(train_df[target_col].value_counts().sort_index())

    print("\nValidation:")
    print(val_df[target_col].value_counts().sort_index())

    print("\nTest:")
    print(test_df[target_col].value_counts().sort_index())


if __name__ == "__main__":
    main()