from pathlib import Path
import json
import warnings

import pandas as pd


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FINAL_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "final_selected_model"
QUESTIONNAIRE_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_questionnaire"
FINAL_ARTIFACT_DIR = PROJECT_ROOT / "outputs" / "tables" / "final_selected_model_artifacts"

SPEC_DIR = PROJECT_ROOT / "outputs" / "specs"
SPEC_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_LIST_PATH = FINAL_MODEL_DIR / "final_selected_feature_list.csv"
MODEL_METADATA_PATH = FINAL_MODEL_DIR / "final_model_metadata.json"
THRESHOLD_CONFIG_PATH = FINAL_MODEL_DIR / "final_threshold_config.json"
CALIBRATION_CONFIG_PATH = FINAL_MODEL_DIR / "final_calibration_config.json"

FEATURE_MAPPING_PATH = QUESTIONNAIRE_DIR / "01_final_model_feature_input_mapping.csv"
BASE_INPUT_PATH = QUESTIONNAIRE_DIR / "02_base_questionnaire_inputs.csv"
ENGINEERED_FEATURE_PATH = QUESTIONNAIRE_DIR / "03_engineered_feature_backend_requirements.csv"
BACKEND_SCHEMA_PATH = QUESTIONNAIRE_DIR / "04_backend_input_schema.json"

THRESHOLD_METRICS_PATH = FINAL_ARTIFACT_DIR / "01_final_selected_threshold_metrics.csv"

CONTRACT_MD_PATH = SPEC_DIR / "model_prediction_contract.md"
CONTRACT_JSON_PATH = SPEC_DIR / "model_prediction_contract.json"
SAMPLE_REQUEST_PATH = SPEC_DIR / "sample_prediction_request.json"
SAMPLE_RESPONSE_PATH = SPEC_DIR / "sample_prediction_response.json"


FORBIDDEN_INPUTS = [
    "FB1",
    "FB2",
    "FB3",
    "FB4",
    "FB5",
    "FB6",
    "bsmas_total",
    "target_at_risk",
    "source_row_id",
]


def load_json(path):
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required file not found: {path}")
        return pd.DataFrame()

    return pd.read_csv(path)


def create_sample_value(row):
    input_type = str(row.get("allowed_input_type", "")).lower()
    input_name = str(row.get("base_input_name", ""))

    if input_name == "age":
        return 16

    if input_name == "gender":
        return "1.0"

    if "ordinal" in input_type:
        return 2

    if "integer" in input_type:
        return 5

    if "number" in input_type:
        return 2.0

    if "categorical" in input_type:
        return "1.0"

    return None


def build_sample_request(base_input_df):
    inputs = {}

    for _, row in base_input_df.iterrows():
        input_name = str(row["base_input_name"])
        inputs[input_name] = create_sample_value(row)

    request = {
        "request_id": "example-request-001",
        "model_version": "final_tuned_catboost_run22",
        "inputs": inputs,
        "notes": [
            "This is a schema example only.",
            "Values must be validated and coded using the same coding as the training dataset.",
            "BSMAS items must not be included as model inputs.",
        ],
    }

    return request


def build_sample_response():
    return {
        "request_id": "example-request-001",
        "model_version": "final_tuned_catboost_run22",
        "raw_model_probability": 0.34,
        "screening_threshold": 0.30,
        "screening_flag": True,
        "screening_decision_label": "flag_for_human_review",
        "calibrated_probability_method": "sigmoid",
        "calibrated_probability": 0.08,
        "risk_band": "watchlist",
        "risk_band_definition": "0.05 <= p < 0.10",
        "disclaimer": (
            "This output is not a diagnosis. It is a screening-support result "
            "that should be reviewed by an appropriate human professional."
        ),
    }


def bool_from_any(value):
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    text = str(value).strip().lower()

    if text in ["true", "1", "yes", "y"]:
        return True

    return False


def build_contract_json(
    feature_list,
    model_metadata,
    threshold_config,
    calibration_config,
    backend_schema,
    base_input_df,
    engineered_df,
):
    base_inputs = []

    for _, row in base_input_df.iterrows():
        base_inputs.append(
            {
                "base_input_name": row.get("base_input_name"),
                "input_group": row.get("input_group"),
                "questionnaire_label": row.get("questionnaire_label"),
                "suggested_question": row.get("suggested_question"),
                "allowed_input_type": row.get("allowed_input_type"),
                "unit": row.get("unit"),
                "frontend_control": row.get("frontend_control"),
                "manual_review_required": bool_from_any(row.get("manual_review_required")),
            }
        )

    engineered_features = []

    for _, row in engineered_df.iterrows():
        engineered_features.append(
            {
                "feature_name": row.get("feature_name"),
                "feature_category": row.get("feature_category"),
                "dependencies_or_base_inputs": row.get("dependencies_or_base_inputs"),
                "backend_action": row.get("backend_action"),
                "formula_or_processing_note": row.get("formula_or_processing_note"),
                "manual_review_required": bool_from_any(row.get("manual_review_required")),
            }
        )

    contract = {
        "contract_name": "psmu_model_prediction_contract",
        "project": "Problematic Social Media Use screening-support model",
        "final_model": {
            "model_label": "final_tuned_catboost_run22",
            "model_family": "CatBoostClassifier",
            "model_file": str(FINAL_MODEL_DIR / "final_selected_catboost_model.cbm"),
            "feature_list_file": str(FEATURE_LIST_PATH),
            "feature_count": len(feature_list),
            "feature_order": feature_list,
            "metadata": model_metadata,
        },
        "input_requirements": {
            "base_inputs": base_inputs,
            "engineered_features": engineered_features,
            "forbidden_inputs": FORBIDDEN_INPUTS,
            "critical_rule": (
                "The backend must pass features to CatBoost in the exact saved feature order."
            ),
        },
        "prediction_logic": {
            "primary_screening_threshold_raw_probability": 0.30,
            "balanced_comparison_threshold_raw_probability": 0.42,
            "screening_flag_rule": "raw_model_probability >= 0.30",
            "screening_decision_labels": {
                "true": "flag_for_human_review",
                "false": "not_flagged_by_screening_threshold",
            },
        },
        "calibration_and_risk_bands": {
            "calibration_method": "sigmoid",
            "probability_used_for_risk_bands": "sigmoid_calibrated_probability",
            "risk_bands": {
                "low": "p < 0.05",
                "watchlist": "0.05 <= p < 0.10",
                "elevated": "0.10 <= p < 0.20",
                "high": "p >= 0.20",
            },
            "calibration_config": calibration_config,
        },
        "validation_requirements": [
            "Reject or flag missing required base inputs.",
            "Reject forbidden inputs if sent by the client.",
            "Validate age as numeric.",
            "Validate gender using the same coding as the training dataset.",
            "Validate RSES and CES-D item responses using the original scale coding.",
            "Validate internet and SNS use values against plausible ranges.",
            "Compute engineered features before prediction.",
            "Apply the same missing-value handling used during model training.",
        ],
        "safety_and_communication": {
            "non_diagnostic_disclaimer": (
                "The model output is not a clinical diagnosis. It is a screening-support "
                "indicator intended to support human review."
            ),
            "recommended_user_message": (
                "This result suggests whether the adolescent should be considered for "
                "further review. It should not be interpreted as a diagnosis of problematic "
                "social media use."
            ),
            "human_review_required": True,
        },
        "source_configs": {
            "threshold_config": threshold_config,
            "backend_schema_from_mapping_step": backend_schema,
        },
    }

    return contract


def markdown_table(df, columns):
    if len(df) == 0:
        return "No rows available."

    available_columns = [col for col in columns if col in df.columns]

    if len(available_columns) == 0:
        return "Requested columns are not available."

    temp = df[available_columns].copy()

    header = "| " + " | ".join(available_columns) + " |"
    separator = "| " + " | ".join(["---"] * len(available_columns)) + " |"

    rows = [header, separator]

    for _, row in temp.iterrows():
        values = []
        for col in available_columns:
            value = row[col]
            if pd.isna(value):
                value = ""
            value = str(value).replace("|", "/")
            value = value.replace("\n", " ").replace("\r", " ")
            values.append(value)

        rows.append("| " + " | ".join(values) + " |")

    return "\n".join(rows)


def build_contract_markdown(
    feature_list,
    model_metadata,
    threshold_config,
    calibration_config,
    base_input_df,
    engineered_df,
    threshold_metrics_df,
):
    compact_base_cols = [
        "base_input_name",
        "input_group",
        "allowed_input_type",
        "frontend_control",
        "manual_review_required",
    ]

    compact_engineered_cols = [
        "feature_name",
        "feature_category",
        "dependencies_or_base_inputs",
        "manual_review_required",
    ]

    lines = []

    lines.append("# Model Prediction Contract")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "This document defines how the final machine-learning model should be used by the future backend. "
        "It is a specification only. It does not implement the backend."
    )
    lines.append("")
    lines.append("## Final selected model")
    lines.append("")
    lines.append("- Model label: `final_tuned_catboost_run22`")
    lines.append("- Model family: CatBoostClassifier")
    lines.append("- Feature set: `combined_item_level_no_sums`")
    lines.append(f"- Feature count: {len(feature_list)}")
    lines.append("- Training strategy: 5:1 training-only undersampling")
    lines.append("- Class weight mode: sqrt ratio weight")
    lines.append("- Primary screening threshold: raw probability >= 0.30")
    lines.append("- Balanced comparison threshold: raw probability >= 0.42")
    lines.append("- Calibrated probability method: sigmoid")
    lines.append("")
    lines.append("## Final model files")
    lines.append("")
    lines.append(f"- Model file: `{FINAL_MODEL_DIR / 'final_selected_catboost_model.cbm'}`")
    lines.append(f"- Feature list: `{FEATURE_LIST_PATH}`")
    lines.append(f"- Threshold config: `{THRESHOLD_CONFIG_PATH}`")
    lines.append(f"- Calibration config: `{CALIBRATION_CONFIG_PATH}`")
    lines.append("")
    lines.append("## Critical backend rule")
    lines.append("")
    lines.append(
        "The backend must compute all engineered features and pass the final 38 features to CatBoost "
        "in the exact saved feature order. Changing feature order or coding will invalidate predictions."
    )
    lines.append("")
    lines.append("## Forbidden inputs")
    lines.append("")
    lines.append(
        "The backend must not use `FB1` to `FB6`, `bsmas_total`, `target_at_risk`, or `source_row_id` as model inputs. "
        "The BSMAS items define the target and would create leakage."
    )
    lines.append("")
    lines.append("## Required base inputs")
    lines.append("")
    lines.append(markdown_table(base_input_df, compact_base_cols))
    lines.append("")
    lines.append("## Engineered backend features")
    lines.append("")
    lines.append(markdown_table(engineered_df, compact_engineered_cols))
    lines.append("")
    lines.append("## Prediction output")
    lines.append("")
    lines.append("The backend should return:")
    lines.append("")
    lines.append("- Raw model probability")
    lines.append("- Screening threshold")
    lines.append("- Screening flag")
    lines.append("- Screening decision label")
    lines.append("- Sigmoid calibrated probability")
    lines.append("- Risk band")
    lines.append("- Non-diagnostic disclaimer")
    lines.append("")
    lines.append("## Risk bands")
    lines.append("")
    lines.append("- Low: p < 0.05")
    lines.append("- Watchlist: 0.05 <= p < 0.10")
    lines.append("- Elevated: 0.10 <= p < 0.20")
    lines.append("- High: p >= 0.20")
    lines.append("")
    lines.append("## Final screening threshold performance")
    lines.append("")

    if len(threshold_metrics_df) > 0:
        display_cols = [
            "split",
            "threshold_type",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "f2",
            "roc_auc",
            "pr_auc",
            "tn",
            "fp",
            "fn",
            "tp",
        ]

        lines.append(markdown_table(threshold_metrics_df, display_cols))
    else:
        lines.append("Threshold metrics file not available.")

    lines.append("")
    lines.append("## Safety statement")
    lines.append("")
    lines.append(
        "This model is not diagnostic. It should be used only as a screening-support tool. "
        "A positive flag means the adolescent may need human review. It does not confirm problematic social media use."
    )
    lines.append("")
    lines.append("## Remaining implementation work")
    lines.append("")
    lines.append("- Implement backend input validation.")
    lines.append("- Implement engineered feature calculation exactly as in the modelling pipeline.")
    lines.append("- Load CatBoost model and apply feature order.")
    lines.append("- Apply raw threshold 0.30 for screening flag.")
    lines.append("- Apply sigmoid calibration for risk-band probability display.")
    lines.append("- Build frontend questionnaire using the reviewed wording and coding.")
    lines.append("- Add clear non-diagnostic wording in the UI.")
    lines.append("")
    lines.append("## Manual review required before app implementation")
    lines.append("")
    lines.append(
        "The questionnaire wording and coding for RSES, CES-D, C40a, SNS_use and engineered feature formulas "
        "must be checked against the original dataset codebook and feature-engineering scripts before frontend/backend implementation."
    )

    return "\n".join(lines)


def main():
    feature_df = load_csv(FEATURE_LIST_PATH)
    feature_list = feature_df["feature_name"].dropna().astype(str).tolist()

    feature_mapping_df = load_csv(FEATURE_MAPPING_PATH)
    base_input_df = load_csv(BASE_INPUT_PATH)
    engineered_df = load_csv(ENGINEERED_FEATURE_PATH)
    threshold_metrics_df = load_csv(THRESHOLD_METRICS_PATH, required=False)

    model_metadata = load_json(MODEL_METADATA_PATH)
    threshold_config = load_json(THRESHOLD_CONFIG_PATH)
    calibration_config = load_json(CALIBRATION_CONFIG_PATH)
    backend_schema = load_json(BACKEND_SCHEMA_PATH)

    contract_json = build_contract_json(
        feature_list=feature_list,
        model_metadata=model_metadata,
        threshold_config=threshold_config,
        calibration_config=calibration_config,
        backend_schema=backend_schema,
        base_input_df=base_input_df,
        engineered_df=engineered_df,
    )

    with open(CONTRACT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(contract_json, f, indent=2)

    sample_request = build_sample_request(base_input_df)
    sample_response = build_sample_response()

    with open(SAMPLE_REQUEST_PATH, "w", encoding="utf-8") as f:
        json.dump(sample_request, f, indent=2)

    with open(SAMPLE_RESPONSE_PATH, "w", encoding="utf-8") as f:
        json.dump(sample_response, f, indent=2)

    markdown_text = build_contract_markdown(
        feature_list=feature_list,
        model_metadata=model_metadata,
        threshold_config=threshold_config,
        calibration_config=calibration_config,
        base_input_df=base_input_df,
        engineered_df=engineered_df,
        threshold_metrics_df=threshold_metrics_df,
    )

    with open(CONTRACT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(markdown_text)

    print("Backend prediction contract created.")
    print(f"Spec folder: {SPEC_DIR}")
    print("")
    print("Files created:")
    print(f"1. {CONTRACT_MD_PATH}")
    print(f"2. {CONTRACT_JSON_PATH}")
    print(f"3. {SAMPLE_REQUEST_PATH}")
    print(f"4. {SAMPLE_RESPONSE_PATH}")
    print("")
    print("Contract summary:")
    print(f"Final feature count: {len(feature_list)}")
    print(f"Base input count: {len(base_input_df)}")
    print(f"Engineered feature count: {len(engineered_df)}")
    print("Primary screening threshold: 0.30")
    print("Calibration method: sigmoid")
    print("")
    print("Important:")
    print(
        "Frontend/backend implementation can now use this contract, but RSES, CES-D, C40a, "
        "SNS_use and engineered formulas still need codebook/formula review."
    )


if __name__ == "__main__":
    main()