












from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


TARGET_COL = "target_at_risk"
RANDOM_STATE = 42


def target_summary(df: pd.DataFrame, split_name: str) -> dict:
    counts = df[TARGET_COL].value_counts().sort_index()
    not_at_risk = int(counts.get(0.0, 0))
    at_risk = int(counts.get(1.0, 0))
    total = int(len(df))
    return {
        "split": split_name,
        "not_at_risk": not_at_risk,
        "at_risk": at_risk,
        "total": total,
        "at_risk_pct": at_risk / total if total else 0.0,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "expanded" / "modeling_dataset_expanded_usable_rows.csv"
    output_dir = project_root / "data" / "processed" / "expanded_shared_splits"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Expanded usable dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Required target column missing: {TARGET_COL}")
    if "source_row_id" not in df.columns:
        raise ValueError("source_row_id is required for traceability. Re-run 17_create_expanded_modeling_dataset.py.")

    train_df, temp_df = train_test_split(
        df,
        test_size=0.36,
        stratify=df[TARGET_COL],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5555555556,
        stratify=temp_df[TARGET_COL],
        random_state=RANDOM_STATE,
    )

    paths = {
        "train": output_dir / "train.csv",
        "validation": output_dir / "validation.csv",
        "test": output_dir / "test.csv",
    }
    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["validation"], index=False)
    test_df.to_csv(paths["test"], index=False)

    split_summary = pd.DataFrame(
        [
            target_summary(train_df, "train"),
            target_summary(val_df, "validation"),
            target_summary(test_df, "test"),
            target_summary(df, "full_usable"),
        ]
    )
    split_summary.to_csv(output_dir / "split_target_distribution.csv", index=False)

    row_id_summary = pd.DataFrame(
        {
            "split": ["train", "validation", "test"],
            "source_row_id_min": [train_df["source_row_id"].min(), val_df["source_row_id"].min(), test_df["source_row_id"].min()],
            "source_row_id_max": [train_df["source_row_id"].max(), val_df["source_row_id"].max(), test_df["source_row_id"].max()],
            "unique_source_row_ids": [train_df["source_row_id"].nunique(), val_df["source_row_id"].nunique(), test_df["source_row_id"].nunique()],
            "row_count": [len(train_df), len(val_df), len(test_df)],
        }
    )
    row_id_summary.to_csv(output_dir / "split_row_id_summary.csv", index=False)


    train_ids = set(train_df["source_row_id"])
    val_ids = set(val_df["source_row_id"])
    test_ids = set(test_df["source_row_id"])
    overlap_report = {
        "train_validation_overlap": len(train_ids & val_ids),
        "train_test_overlap": len(train_ids & test_ids),
        "validation_test_overlap": len(val_ids & test_ids),
        "all_split_unique_ids": len(train_ids | val_ids | test_ids),
        "full_usable_rows": len(df),
    }
    with open(output_dir / "split_overlap_check.json", "w", encoding="utf-8") as f:
        json.dump(overlap_report, f, indent=2)

    metadata = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "random_state": RANDOM_STATE,
        "first_split_test_size": 0.36,
        "second_split_test_size": 0.5555555556,
        "target_col": TARGET_COL,
        "paths": {k: str(v) for k, v in paths.items()},
        "overlap_report": overlap_report,
    }
    with open(output_dir / "expanded_split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Expanded shared splits created.")
    print(split_summary.to_string(index=False))
    print("Overlap check:")
    print(json.dumps(overlap_report, indent=2))


if __name__ == "__main__":
    main()
