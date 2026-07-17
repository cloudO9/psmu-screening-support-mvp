from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "validation.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "expanded_shared_splits" / "test.csv"

FEATURE_LIST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_selected_model"
    / "final_selected_feature_list.csv"
)

FINAL_MODEL_METADATA_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_selected_model"
    / "final_model_metadata.json"
)

THRESHOLD_CONFIG_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_selected_model"
    / "final_threshold_config.json"
)

CALIBRATION_CONFIG_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_selected_model"
    / "final_calibration_config.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_questionnaire"
SPEC_DIR = PROJECT_ROOT / "outputs" / "specs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC_DIR.mkdir(parents=True, exist_ok=True)

FORBIDDEN_FEATURES = {
    "FB1",
    "FB2",
    "FB3",
    "FB4",
    "FB5",
    "FB6",
    "bsmas_total",
    "target_at_risk",
    "source_row_id",
}

KNOWN_DIRECT_INPUTS = {
    "Age": {
        "input_group": "demographic",
        "base_input_name": "age",
        "questionnaire_label": "Age",
        "suggested_question": "What is your age?",
        "allowed_input_type": "number",
        "unit": "years",
        "frontend_control": "number_input",
        "required_for_app": True,
    },
    "Gender": {
        "input_group": "demographic",
        "base_input_name": "gender",
        "questionnaire_label": "Gender",
        "suggested_question": "What is your gender?",
        "allowed_input_type": "categorical",
        "unit": "coded category matching training data",
        "frontend_control": "select",
        "required_for_app": True,
    },
    "C38a_R": {
        "input_group": "internet_use",
        "base_input_name": "weekday_internet_hours",
        "questionnaire_label": "Typical weekday internet use",
        "suggested_question": "On a typical weekday, about how many hours do you use the internet?",
        "allowed_input_type": "number",
        "unit": "hours",
        "frontend_control": "number_input",
        "required_for_app": True,
    },
    "C38b_R": {
        "input_group": "internet_use",
        "base_input_name": "weekend_internet_hours",
        "questionnaire_label": "Typical weekend internet use",
        "suggested_question": "On a typical weekend day, about how many hours do you use the internet?",
        "allowed_input_type": "number",
        "unit": "hours",
        "frontend_control": "number_input",
        "required_for_app": True,
    },
    "C39a": {
        "input_group": "sns_use",
        "base_input_name": "sns_days_last_week",
        "questionnaire_label": "Social media days used last week",
        "suggested_question": "On how many days in the past week did you use social media?",
        "allowed_input_type": "integer",
        "unit": "days",
        "frontend_control": "number_input",
        "required_for_app": True,
    },
    "C40a": {
        "input_group": "sns_use",
        "base_input_name": "sns_hours_last_30_days",
        "questionnaire_label": "Social media use in the last 30 days",
        "suggested_question": "According to the dataset coding, record the social media use value corresponding to C40a.",
        "allowed_input_type": "number",
        "unit": "dataset-coded hours/value",
        "frontend_control": "number_input",
        "required_for_app": True,
    },
    "C37_weekday_sum": {
        "input_group": "internet_use",
        "base_input_name": "weekday_internet_sum",
        "questionnaire_label": "Weekday internet use sum",
        "suggested_question": "Enter the weekday internet-use sum as computed from the daily internet-use items.",
        "allowed_input_type": "number",
        "unit": "dataset-coded sum",
        "frontend_control": "computed_or_number_input",
        "required_for_app": True,
    },
    "C37_weekend_sum": {
        "input_group": "internet_use",
        "base_input_name": "weekend_internet_sum",
        "questionnaire_label": "Weekend internet use sum",
        "suggested_question": "Enter the weekend internet-use sum as computed from the daily internet-use items.",
        "allowed_input_type": "number",
        "unit": "dataset-coded sum",
        "frontend_control": "computed_or_number_input",
        "required_for_app": True,
    },
    "Weekly_Internet_time2": {
        "input_group": "internet_use",
        "base_input_name": "weekly_internet_time",
        "questionnaire_label": "Weekly internet time",
        "suggested_question": "Weekly internet time should be computed using the same formula used in the modelling dataset.",
        "allowed_input_type": "number",
        "unit": "hours per week",
        "frontend_control": "computed_backend_feature",
        "required_for_app": True,
    },
    "Weekly_SNS_time2": {
        "input_group": "sns_use",
        "base_input_name": "weekly_sns_time",
        "questionnaire_label": "Weekly social media time",
        "suggested_question": "Weekly social media time should be computed using the same formula used in the modelling dataset.",
        "allowed_input_type": "number",
        "unit": "hours per week",
        "frontend_control": "computed_backend_feature",
        "required_for_app": True,
    },
    "SNS_use": {
        "input_group": "sns_use",
        "base_input_name": "sns_use",
        "questionnaire_label": "Social media use",
        "suggested_question": "Record the social media use value corresponding to the original SNS_use variable.",
        "allowed_input_type": "number_or_category",
        "unit": "dataset-coded value",
        "frontend_control": "number_or_select",
        "required_for_app": True,
    },
}


RSES_ITEM_LABELS = {
    "RSES1": "RSES item 1",
    "RSES2": "RSES item 2",
    "RSES3": "RSES item 3",
    "RSES4": "RSES item 4",
    "RSES5": "RSES item 5",
    "RSES6": "RSES item 6",
    "RSES7": "RSES item 7",
    "RSES8": "RSES item 8",
    "RSES9": "RSES item 9",
    "RSES10": "RSES item 10",
}

CESD_ITEM_LABELS = {
    "CESD1": "CES-D item 1",
    "CESD2": "CES-D item 2",
    "CESD3": "CES-D item 3",
    "CESD4": "CES-D item 4",
    "CESD5": "CES-D item 5",
    "CESD6": "CES-D item 6",
}


def load_feature_list():
    if not FEATURE_LIST_PATH.exists():
        raise FileNotFoundError(f"Feature list not found: {FEATURE_LIST_PATH}")

    df = pd.read_csv(FEATURE_LIST_PATH)

    if "feature_name" not in df.columns:
        raise ValueError(f"feature_name column missing in {FEATURE_LIST_PATH}")

    return df["feature_name"].dropna().astype(str).tolist()


def safe_json_load(path):
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_numeric_stats(df, feature):
    if feature not in df.columns:
        return {
            "train_missing_count": np.nan,
            "train_missing_pct": np.nan,
            "train_min": np.nan,
            "train_max": np.nan,
            "train_mean": np.nan,
            "train_median": np.nan,
            "train_unique_count": np.nan,
            "observed_dtype": "not_found",
        }

    series = df[feature]
    missing_count = int(series.isna().sum())
    missing_pct = float(series.isna().mean())
    unique_count = int(series.nunique(dropna=True))

    numeric_series = pd.to_numeric(series, errors="coerce")

    if numeric_series.notna().sum() > 0:
        train_min = float(numeric_series.min())
        train_max = float(numeric_series.max())
        train_mean = float(numeric_series.mean())
        train_median = float(numeric_series.median())
    else:
        train_min = np.nan
        train_max = np.nan
        train_mean = np.nan
        train_median = np.nan

    return {
        "train_missing_count": missing_count,
        "train_missing_pct": missing_pct,
        "train_min": train_min,
        "train_max": train_max,
        "train_mean": train_mean,
        "train_median": train_median,
        "train_unique_count": unique_count,
        "observed_dtype": str(series.dtype),
    }


def infer_feature_category(feature):
    if feature in FORBIDDEN_FEATURES:
        return "forbidden_target_or_leakage"

    if feature == "Age" or feature == "Gender":
        return "demographic"

    if feature.startswith("RSES"):
        return "self_esteem_item"

    if feature.startswith("CESD"):
        return "depressive_symptom_item"

    lowered = feature.lower()

    if "rses" in lowered:
        return "self_esteem_engineered"

    if "cesd" in lowered:
        return "depressive_symptom_engineered"

    if "sns" in lowered:
        return "social_media_use_engineered"

    if "internet" in lowered:
        return "internet_use_engineered"

    if feature.startswith("C37") or feature.startswith("C38") or feature.startswith("C39") or feature.startswith("C40"):
        return "internet_or_social_media_use"

    if "ratio" in lowered:
        return "ratio_engineered"

    if "flag" in lowered:
        return "binary_flag_engineered"

    if "mean" in lowered or "avg" in lowered:
        return "aggregate_engineered"

    return "other_model_feature"


def infer_dependencies(feature):
    lowered = feature.lower()

    if feature in KNOWN_DIRECT_INPUTS:
        return [KNOWN_DIRECT_INPUTS[feature]["base_input_name"]]

    if feature.startswith("RSES") and feature[4:].isdigit():
        return [feature]

    if feature.startswith("CESD") and feature[4:].isdigit():
        return [feature]

    dependency_rules = {
        "rses_negative_statement_mean_raw": ["RSES item subset used in feature engineering script"],
        "rses_positive_statement_mean_raw": ["RSES item subset used in feature engineering script"],
        "cesd_affective_mean": ["CESD item subset used in feature engineering script"],
        "cesd_effort_concentration_mean": ["CESD item subset used in feature engineering script"],
        "weekly_sns_to_internet_ratio": ["Weekly_SNS_time2", "Weekly_Internet_time2"],
        "sns_hours_per_sns_day": ["Weekly_SNS_time2", "C39a"],
        "sns_30day_avg_daily_hours": ["C40a"],
        "sns_ratio_x_cesd_sum": ["weekly_sns_to_internet_ratio", "CESD_sum"],
        "sns_x_cesd_sum": ["Weekly_SNS_time2", "CESD_sum"],
        "internet_time_x_cesd_sum": ["Weekly_Internet_time2", "CESD_sum"],
        "weekly_sns_40plus_flag": ["Weekly_SNS_time2"],
        "weekly_internet_40plus_flag": ["Weekly_Internet_time2"],
        "weekend_heavy_ratio": ["C37_weekend_sum", "C37_weekday_sum"],
    }

    if feature in dependency_rules:
        return dependency_rules[feature]

    if "ratio" in lowered:
        return ["requires formula confirmation from feature engineering script"]

    if "mean" in lowered or "avg" in lowered:
        return ["requires aggregate formula confirmation from feature engineering script"]

    if "flag" in lowered:
        return ["requires binary threshold formula confirmation from feature engineering script"]

    return [feature]


def infer_questionnaire_mapping(feature):
    if feature in FORBIDDEN_FEATURES:
        return {
            "input_group": "forbidden",
            "base_input_name": feature,
            "questionnaire_label": feature,
            "suggested_question": "Do not collect as model input. This is target or leakage-related.",
            "allowed_input_type": "not_allowed",
            "unit": "not_applicable",
            "frontend_control": "do_not_use",
            "required_for_app": False,
            "direct_or_engineered": "forbidden",
            "backend_action": "exclude_from_model_input",
            "formula_or_processing_note": "Forbidden because it defines or leaks the target.",
            "manual_review_required": True,
        }

    if feature in KNOWN_DIRECT_INPUTS:
        base = KNOWN_DIRECT_INPUTS[feature].copy()
        base.update(
            {
                "direct_or_engineered": "direct_or_precomputed_dataset_feature",
                "backend_action": "accept_or_compute_then_pass_to_model",
                "formula_or_processing_note": "Use the same coding and preprocessing as the final modelling dataset.",
                "manual_review_required": feature in {"C40a", "SNS_use", "Weekly_Internet_time2", "Weekly_SNS_time2", "C37_weekday_sum", "C37_weekend_sum"},
            }
        )
        return base

    if feature in RSES_ITEM_LABELS:
        return {
            "input_group": "self_esteem",
            "base_input_name": feature,
            "questionnaire_label": RSES_ITEM_LABELS[feature],
            "suggested_question": f"Use the validated wording for {feature} from the original RSES questionnaire/codebook.",
            "allowed_input_type": "ordinal",
            "unit": "Likert-coded response matching training data",
            "frontend_control": "radio_or_select",
            "required_for_app": True,
            "direct_or_engineered": "direct_questionnaire_item",
            "backend_action": "validate_code_then_pass_to_model",
            "formula_or_processing_note": "Do not rewrite validated scale wording without checking the questionnaire/codebook.",
            "manual_review_required": True,
        }

    if feature in CESD_ITEM_LABELS:
        return {
            "input_group": "depressive_symptoms",
            "base_input_name": feature,
            "questionnaire_label": CESD_ITEM_LABELS[feature],
            "suggested_question": f"Use the validated wording for {feature} from the original CES-D questionnaire/codebook.",
            "allowed_input_type": "ordinal",
            "unit": "Likert-coded response matching training data",
            "frontend_control": "radio_or_select",
            "required_for_app": True,
            "direct_or_engineered": "direct_questionnaire_item",
            "backend_action": "validate_code_then_pass_to_model",
            "formula_or_processing_note": "Do not rewrite validated scale wording without checking the questionnaire/codebook.",
            "manual_review_required": True,
        }

    category = infer_feature_category(feature)
    dependencies = infer_dependencies(feature)

    return {
        "input_group": category,
        "base_input_name": feature,
        "questionnaire_label": feature,
        "suggested_question": "No direct frontend question. Compute this feature in the backend from base questionnaire inputs.",
        "allowed_input_type": "computed",
        "unit": "computed feature",
        "frontend_control": "not_directly_asked",
        "required_for_app": True,
        "direct_or_engineered": "engineered_feature",
        "backend_action": "compute_from_base_inputs_then_pass_to_model",
        "formula_or_processing_note": "Dependencies: " + "; ".join(dependencies),
        "manual_review_required": True,
    }


def build_feature_mapping(features, train_df):
    rows = []

    for position, feature in enumerate(features, start=1):
        mapping = infer_questionnaire_mapping(feature)
        stats = infer_numeric_stats(train_df, feature)
        dependencies = infer_dependencies(feature)

        row = {
            "model_feature_order": position,
            "feature_name": feature,
            "feature_category": infer_feature_category(feature),
            "dependencies_or_base_inputs": "; ".join(dependencies),
            **mapping,
            **stats,
        }

        rows.append(row)

    return pd.DataFrame(rows)


def build_base_input_table(feature_mapping_df):
    rows = []

    for _, row in feature_mapping_df.iterrows():
        if row["direct_or_engineered"] in ["forbidden"]:
            continue

        if row["direct_or_engineered"] in ["direct_questionnaire_item", "direct_or_precomputed_dataset_feature"]:
            rows.append(
                {
                    "base_input_name": row["base_input_name"],
                    "input_group": row["input_group"],
                    "questionnaire_label": row["questionnaire_label"],
                    "suggested_question": row["suggested_question"],
                    "allowed_input_type": row["allowed_input_type"],
                    "unit": row["unit"],
                    "frontend_control": row["frontend_control"],
                    "required_for_app": row["required_for_app"],
                    "source_model_feature": row["feature_name"],
                    "manual_review_required": row["manual_review_required"],
                }
            )

    base_df = pd.DataFrame(rows)

    if len(base_df) == 0:
        return base_df

    base_df = (
        base_df.drop_duplicates(subset=["base_input_name"])
        .sort_values(["input_group", "base_input_name"])
        .reset_index(drop=True)
    )

    return base_df


def build_engineered_feature_table(feature_mapping_df):
    engineered_df = feature_mapping_df[
        feature_mapping_df["direct_or_engineered"] == "engineered_feature"
    ].copy()

    cols = [
        "feature_name",
        "feature_category",
        "dependencies_or_base_inputs",
        "backend_action",
        "formula_or_processing_note",
        "manual_review_required",
        "train_missing_pct",
        "train_min",
        "train_max",
        "train_mean",
        "train_median",
    ]

    return engineered_df[cols].reset_index(drop=True)


def build_backend_schema(feature_mapping_df):
    feature_order = feature_mapping_df["feature_name"].tolist()

    schema = {
        "model_input_contract_name": "psmu_final_catboost_input_contract",
        "final_model": "final_tuned_catboost_run22",
        "model_feature_count": len(feature_order),
        "feature_order_required_by_model": feature_order,
        "forbidden_inputs": sorted(list(FORBIDDEN_FEATURES)),
        "screening_threshold_raw_probability": 0.30,
        "balanced_comparison_threshold_raw_probability": 0.42,
        "calibrated_probability_method": "sigmoid",
        "risk_bands": {
            "low": "p < 0.05",
            "watchlist": "0.05 <= p < 0.10",
            "elevated": "0.10 <= p < 0.20",
            "high": "p >= 0.20",
        },
        "backend_requirement": [
            "Validate all raw inputs.",
            "Use the same coding as the training dataset.",
            "Compute engineered features before model prediction.",
            "Pass features to CatBoost in the exact saved feature order.",
            "Use raw model probability >= 0.30 for the primary screening flag.",
            "Use sigmoid calibrated probability for risk-band display.",
            "Do not use BSMAS items as model inputs.",
            "Show non-diagnostic wording in the app.",
        ],
    }

    return schema


def build_decision_notes(feature_mapping_df):
    total_features = len(feature_mapping_df)
    direct_count = int(
        feature_mapping_df["direct_or_engineered"]
        .isin(["direct_questionnaire_item", "direct_or_precomputed_dataset_feature"])
        .sum()
    )
    engineered_count = int((feature_mapping_df["direct_or_engineered"] == "engineered_feature").sum())
    manual_review_count = int(feature_mapping_df["manual_review_required"].sum())

    lines = []
    lines.append("# Final Questionnaire and Feature Mapping")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "This document maps the final selected CatBoost model features to the questionnaire and backend inputs required for the future frontend/backend implementation."
    )
    lines.append("")
    lines.append("## Final model")
    lines.append("")
    lines.append("- Model: tuned CatBoost Run 22")
    lines.append("- Feature set: combined_item_level_no_sums")
    lines.append(f"- Feature count: {total_features}")
    lines.append("- Primary screening threshold: raw probability >= 0.30")
    lines.append("- Balanced comparison threshold: raw probability >= 0.42")
    lines.append("- Risk-band probability: sigmoid calibrated probability")
    lines.append("")
    lines.append("## Input design rule")
    lines.append("")
    lines.append(
        "The frontend should collect base questionnaire inputs. The backend should compute engineered features and pass the final 38 features to the saved CatBoost model in the exact saved feature order."
    )
    lines.append("")
    lines.append("## Leakage rule")
    lines.append("")
    lines.append(
        "FB1 to FB6, bsmas_total and target_at_risk must not be used as model inputs because BSMAS defines the target."
    )
    lines.append("")
    lines.append("## Mapping summary")
    lines.append("")
    lines.append(f"- Total model features: {total_features}")
    lines.append(f"- Direct or precomputed input features: {direct_count}")
    lines.append(f"- Engineered features requiring backend computation: {engineered_count}")
    lines.append(f"- Items requiring manual wording/formula review: {manual_review_count}")
    lines.append("")
    lines.append("## Important implementation warning")
    lines.append("")
    lines.append(
        "For RSES and CES-D items, use the exact validated wording and coding from the original questionnaire or dataset codebook. Do not invent final scale wording in the frontend."
    )
    lines.append("")
    lines.append(
        "For engineered variables, the backend must reproduce the formulas used in the modelling dataset creation script before deployment."
    )

    return "\n".join(lines)


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    features = load_feature_list()

    forbidden_in_model = [feature for feature in features if feature in FORBIDDEN_FEATURES]

    if forbidden_in_model:
        raise ValueError(f"Forbidden leakage features found in final feature list: {forbidden_in_model}")

    missing_in_train = [feature for feature in features if feature not in train_df.columns]
    missing_in_val = [feature for feature in features if feature not in val_df.columns]
    missing_in_test = [feature for feature in features if feature not in test_df.columns]

    if missing_in_train or missing_in_val or missing_in_test:
        raise ValueError(
            "Some final model features are missing from splits. "
            f"Train missing: {missing_in_train}. "
            f"Validation missing: {missing_in_val}. "
            f"Test missing: {missing_in_test}."
        )

    feature_mapping_df = build_feature_mapping(features, train_df)
    base_input_df = build_base_input_table(feature_mapping_df)
    engineered_df = build_engineered_feature_table(feature_mapping_df)
    backend_schema = build_backend_schema(feature_mapping_df)

    model_metadata = safe_json_load(FINAL_MODEL_METADATA_PATH)
    threshold_config = safe_json_load(THRESHOLD_CONFIG_PATH)
    calibration_config = safe_json_load(CALIBRATION_CONFIG_PATH)

    feature_mapping_path = OUTPUT_DIR / "01_final_model_feature_input_mapping.csv"
    base_input_path = OUTPUT_DIR / "02_base_questionnaire_inputs.csv"
    engineered_path = OUTPUT_DIR / "03_engineered_feature_backend_requirements.csv"
    backend_schema_path = OUTPUT_DIR / "04_backend_input_schema.json"
    decision_note_path = OUTPUT_DIR / "05_questionnaire_mapping_decision_note.md"
    compact_path = OUTPUT_DIR / "06_compact_frontend_question_list.csv"

    feature_mapping_df.to_csv(feature_mapping_path, index=False)
    base_input_df.to_csv(base_input_path, index=False)
    engineered_df.to_csv(engineered_path, index=False)

    with open(backend_schema_path, "w", encoding="utf-8") as f:
        json.dump(backend_schema, f, indent=2)

    decision_note = build_decision_notes(feature_mapping_df)

    with open(decision_note_path, "w", encoding="utf-8") as f:
        f.write(decision_note)

    compact_cols = [
        "base_input_name",
        "input_group",
        "questionnaire_label",
        "suggested_question",
        "allowed_input_type",
        "unit",
        "frontend_control",
        "manual_review_required",
    ]

    if len(base_input_df) > 0:
        base_input_df[compact_cols].to_csv(compact_path, index=False)
    else:
        pd.DataFrame(columns=compact_cols).to_csv(compact_path, index=False)

    combined_metadata = {
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "test_path": str(TEST_PATH),
        "feature_list_path": str(FEATURE_LIST_PATH),
        "final_model_metadata": model_metadata,
        "threshold_config": threshold_config,
        "calibration_config": calibration_config,
        "outputs": {
            "feature_mapping": str(feature_mapping_path),
            "base_questionnaire_inputs": str(base_input_path),
            "engineered_feature_backend_requirements": str(engineered_path),
            "backend_input_schema": str(backend_schema_path),
            "decision_note": str(decision_note_path),
            "compact_frontend_question_list": str(compact_path),
        },
    }

    metadata_path = OUTPUT_DIR / "07_questionnaire_mapping_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(combined_metadata, f, indent=2)

    summary_path = OUTPUT_DIR / "08_questionnaire_mapping_summary.txt"

    lines = []
    lines.append("Final questionnaire and feature input mapping complete.")
    lines.append(f"Output folder: {OUTPUT_DIR}")
    lines.append("")
    lines.append("Files created:")
    lines.append(f"1. {feature_mapping_path}")
    lines.append(f"2. {base_input_path}")
    lines.append(f"3. {engineered_path}")
    lines.append(f"4. {backend_schema_path}")
    lines.append(f"5. {decision_note_path}")
    lines.append(f"6. {compact_path}")
    lines.append("")
    lines.append("Mapping counts:")
    lines.append(f"Total final model features: {len(feature_mapping_df)}")
    lines.append(f"Base questionnaire/direct inputs: {len(base_input_df)}")
    lines.append(f"Engineered backend features: {len(engineered_df)}")
    lines.append("")
    lines.append("Base questionnaire inputs:")
    if len(base_input_df) > 0:
        lines.append(base_input_df[compact_cols].to_string(index=False))
    else:
        lines.append("No direct base inputs identified.")
    lines.append("")
    lines.append("Engineered backend features:")
    if len(engineered_df) > 0:
        lines.append(engineered_df.to_string(index=False))
    else:
        lines.append("No engineered features identified.")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Final questionnaire and feature input mapping complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("")
    print("Mapping counts:")
    print(f"Total final model features: {len(feature_mapping_df)}")
    print(f"Base questionnaire/direct inputs: {len(base_input_df)}")
    print(f"Engineered backend features: {len(engineered_df)}")
    print("")
    print("Base questionnaire inputs:")
    if len(base_input_df) > 0:
        print(base_input_df[compact_cols].to_string(index=False))
    else:
        print("No direct base inputs identified.")
    print("")
    print("Engineered backend features:")
    if len(engineered_df) > 0:
        print(engineered_df.to_string(index=False))
    else:
        print("No engineered features identified.")


if __name__ == "__main__":
    main()