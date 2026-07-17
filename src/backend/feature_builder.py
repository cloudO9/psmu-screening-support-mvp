from typing import Dict, List
import math

import numpy as np
import pandas as pd

from .schemas import QuestionnaireInputs
from .validation_contract import derive_questionnaire_values


RSES_POSITIVE_ITEMS = ["RSES1", "RSES3", "RSES4", "RSES7", "RSES10"]
RSES_NEGATIVE_ITEMS = ["RSES2", "RSES5", "RSES6", "RSES8", "RSES9"]
CESD_AFFECTIVE_ITEMS = ["CESD3", "CESD5"]
CESD_EFFORT_ITEMS = ["CESD2", "CESD4", "CESD6"]


def safe_divide(numerator: float, denominator: float) -> float:
    try:
        if denominator is None or float(denominator) <= 0:
            return np.nan
        return float(numerator) / float(denominator)
    except Exception:
        return np.nan


def mean_from_items(data: Dict[str, float], items: List[str]) -> float:
    values = [
        float(data[item])
        for item in items
        if item in data and data[item] is not None and not math.isnan(float(data[item]))
    ]
    if not values:
        return np.nan
    return float(sum(values) / len(values))


def build_model_features(inputs: QuestionnaireInputs, feature_order: List[str]) -> pd.DataFrame:
    data = inputs.model_dump()
    derived = derive_questionnaire_values(data)

    values = {
        "C37_weekday_sum": float(data["weekday_internet_sum"]),
        "C37_weekend_sum": float(data["weekend_internet_sum"]),
        "C38a_R": float(data["weekday_internet_hours"]),
        "C38b_R": float(data["weekend_internet_hours"]),
        "C39a": float(data["sns_days_last_week"]),
        "C40a": float(data["sns_hours_last_30_days"]),
        "Weekly_Internet_time2": derived["weekly_internet_time"],
        "Weekly_SNS_time2": derived["weekly_sns_time"],
        "Internet_use": derived["internet_use"],
        "SNS_use": derived["sns_use"],
        "Age": float(data["age"]),
        "Gender": str(int(data["gender"])),
    }

    values["internet_total_days"] = values["C37_weekday_sum"] + values["C37_weekend_sum"]
    values["weekend_heavy_ratio"] = safe_divide(
        values["C37_weekend_sum"], values["internet_total_days"]
    )
    values["weekend_minus_weekday_hours"] = values["C38b_R"] - values["C38a_R"]
    values["weekly_sns_to_internet_ratio"] = safe_divide(
        values["Weekly_SNS_time2"], values["Weekly_Internet_time2"]
    )
    values["sns_hours_per_sns_day"] = safe_divide(values["Weekly_SNS_time2"], values["C39a"])
    values["sns_30day_avg_daily_hours"] = safe_divide(values["C40a"], 30.0)

    for item in [f"RSES{i}" for i in range(1, 11)]:
        values[item] = float(data[item])

    for item in [f"CESD{i}" for i in range(1, 7)]:
        values[item] = float(data[item])

    values["rses_positive_statement_mean_raw"] = mean_from_items(values, RSES_POSITIVE_ITEMS)
    values["rses_negative_statement_mean_raw"] = mean_from_items(values, RSES_NEGATIVE_ITEMS)
    values["cesd_affective_mean"] = mean_from_items(values, CESD_AFFECTIVE_ITEMS)
    values["cesd_effort_concentration_mean"] = mean_from_items(values, CESD_EFFORT_ITEMS)

    missing = [feature for feature in feature_order if feature not in values]
    if missing:
        raise ValueError(f"Feature builder did not create required model features: {missing}")

    ordered = {feature: values[feature] for feature in feature_order}
    return pd.DataFrame([ordered], columns=feature_order)
