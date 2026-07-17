








from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path


def copy_path(src: Path, dst: Path, manifest: list[dict]) -> None:

    record = {
        "source": str(src),
        "destination": str(dst),
        "exists": src.exists(),
        "type": "directory" if src.is_dir() else "file" if src.is_file() else "missing",
    }

    if not src.exists():
        manifest.append(record)
        return

    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    record["copied"] = True
    manifest.append(record)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    archive_root = project_root / "archive" / "current_8_feature_pipeline"
    archive_root.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []

    items_to_archive = [
        "README.md",
        "requirements.txt",
        "data/processed/modeling_dataset_all_rows.csv",
        "data/processed/modeling_dataset_usable_rows.csv",
        "data/processed/modeling_missing_summary.csv",
        "data/processed/target_distribution.csv",
        "data/processed/shared_splits",
        "src",
        "outputs/tables/raw_dataset_column_names.csv",
        "outputs/tables/raw_dataset_column_summary.csv",
        "outputs/tables/supervisor_task_01_class_weights",
        "outputs/tables/supervisor_task_02_data_processing_audit",
        "outputs/tables/supervisor_task_03_feature_inspection",
        "outputs/tables/supervisor_task_07_model_validation_comparison",
        "outputs/tables/final_model_summary",
        "outputs/tables/final_catboost_explainability",
        "outputs/figures/final_catboost_explainability",
        "outputs/models/catboost_feature_set_experiments",
        "outputs/models/catboost_balancing_experiments",
        "outputs/models/catboost_tuning_best_balancing",
        "outputs/models/catboost_extra_undersampling_ratios",
        "outputs/models/final_test_evaluation_best_catboost",
        "outputs/models/probability_calibration_final_catboost",
        "outputs/models/soft_voting_ensemble_experiment",
        "outputs/models/xgboost_experiments",
        "outputs/models/random_forest_experiments",
    ]

    for rel in items_to_archive:
        copy_path(project_root / rel, archive_root / rel, manifest)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(project_root),
        "archive_root": str(archive_root),
        "items_requested": len(items_to_archive),
        "items_found": sum(1 for item in manifest if item["exists"]),
        "items_missing": sum(1 for item in manifest if not item["exists"]),
    }

    with open(archive_root / "archive_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "items": manifest}, f, indent=2)

    with open(archive_root / "archive_summary.txt", "w", encoding="utf-8") as f:
        f.write("Current 8-feature pipeline archive\n")
        f.write("==================================\n")
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")

    print("Archive complete.")
    print(f"Archive folder: {archive_root}")
    print(f"Items found: {summary['items_found']}")
    print(f"Items missing: {summary['items_missing']}")


if __name__ == "__main__":
    main()
