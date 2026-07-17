from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


CONTRACT_PATH = Path(__file__).resolve().parents[2] / "config" / "questionnaire_validation_contract.json"


def _load_contract() -> Dict[str, Any]:
    if not CONTRACT_PATH.exists():
        raise FileNotFoundError(f"Validation contract not found: {CONTRACT_PATH}")
    with CONTRACT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


VALIDATION_CONTRACT = _load_contract()
FIELD_RULES = VALIDATION_CONTRACT["fields"]
INTERNET_HOUR_VALUES = tuple(float(value) for value in VALIDATION_CONTRACT["internet_hour_values"])
SNS_DAY_CODE_TO_DAYS = {
    int(code): int(days) for code, days in VALIDATION_CONTRACT["sns_day_code_to_days"].items()
}
SNS_HOUR_CODE_TO_HOURS = {
    int(code): float(hours) for code, hours in VALIDATION_CONTRACT["sns_hour_code_to_hours"].items()
}


def allowed_values(field_name: str) -> tuple:
    return tuple(FIELD_RULES[field_name]["allowed_values"])


def derive_questionnaire_values(data: Dict[str, Any]) -> Dict[str, float]:
    weekly_internet_time = (
        float(data["weekday_internet_sum"]) * float(data["weekday_internet_hours"])
        + float(data["weekend_internet_sum"]) * float(data["weekend_internet_hours"])
    )

    sns_days = SNS_DAY_CODE_TO_DAYS[int(data["sns_days_last_week"])]
    sns_hours = SNS_HOUR_CODE_TO_HOURS[int(data["sns_hours_last_30_days"])]
    weekly_sns_time = float(sns_days) * float(sns_hours)

    return {
        "weekly_internet_time": float(weekly_internet_time),
        "internet_use": 1.0 if weekly_internet_time > 0 else 0.0,
        "weekly_sns_time": float(weekly_sns_time),
        "sns_use": 1.0 if weekly_sns_time > 0 else 0.0,
    }
