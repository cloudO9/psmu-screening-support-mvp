from typing import Dict, List, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from .validation_contract import allowed_values


StrictNumber = Union[StrictInt, StrictFloat]
INTEGER_FIELDS = (
    "age",
    "gender",
    "weekday_internet_sum",
    "weekend_internet_sum",
    "sns_days_last_week",
    "sns_hours_last_30_days",
    "RSES1",
    "RSES2",
    "RSES3",
    "RSES4",
    "RSES5",
    "RSES6",
    "RSES7",
    "RSES8",
    "RSES9",
    "RSES10",
    "CESD1",
    "CESD2",
    "CESD3",
    "CESD4",
    "CESD5",
    "CESD6",
)
NUMERIC_CODE_FIELDS = ("weekday_internet_hours", "weekend_internet_hours")


class QuestionnaireInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    age: StrictInt
    gender: StrictInt

    weekday_internet_sum: StrictInt
    weekend_internet_sum: StrictInt
    weekday_internet_hours: StrictNumber
    weekend_internet_hours: StrictNumber

    sns_days_last_week: StrictInt
    sns_hours_last_30_days: StrictInt

    RSES1: StrictInt
    RSES2: StrictInt
    RSES3: StrictInt
    RSES4: StrictInt
    RSES5: StrictInt
    RSES6: StrictInt
    RSES7: StrictInt
    RSES8: StrictInt
    RSES9: StrictInt
    RSES10: StrictInt

    CESD1: StrictInt
    CESD2: StrictInt
    CESD3: StrictInt
    CESD4: StrictInt
    CESD5: StrictInt
    CESD6: StrictInt

    @field_validator(*INTEGER_FIELDS)
    @classmethod
    def validate_integer_allowed_values(cls, value: int, info):
        permitted = allowed_values(info.field_name)
        if value not in permitted:
            raise ValueError(
                f"{info.field_name} must be one of: {', '.join(str(item) for item in permitted)}"
            )
        return value

    @field_validator(*NUMERIC_CODE_FIELDS)
    @classmethod
    def validate_numeric_allowed_values(cls, value: StrictNumber, info):
        numeric_value = float(value)
        permitted = tuple(float(item) for item in allowed_values(info.field_name))
        if numeric_value not in permitted:
            raise ValueError(
                f"{info.field_name} must be one of: {', '.join(str(item) for item in permitted)}"
            )
        return numeric_value

    @model_validator(mode="after")
    def validate_cross_field_consistency(self):
        weekday_no_days = self.weekday_internet_sum == 0
        weekday_no_hours = float(self.weekday_internet_hours) == 0
        if weekday_no_days != weekday_no_hours:
            raise ValueError(
                "Monday to Thursday internet-use days and typical hours must both indicate no use, or both indicate some use."
            )

        weekend_no_days = self.weekend_internet_sum == 0
        weekend_no_hours = float(self.weekend_internet_hours) == 0
        if weekend_no_days != weekend_no_hours:
            raise ValueError(
                "Friday to Sunday internet-use days and typical hours must both indicate no use, or both indicate some use."
            )

        no_sns_days = self.sns_days_last_week == 1
        no_sns_hours = self.sns_hours_last_30_days == 1
        if no_sns_days != no_sns_hours:
            raise ValueError(
                "Social media days and social media time must both be set to None, or both indicate some use."
            )
        return self


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: Optional[StrictStr] = None
    model_version: Optional[StrictStr] = None
    inputs: QuestionnaireInputs


class ExplanationFeature(BaseModel):
    feature: str
    contribution: float
    direction: str


class PredictionResponse(BaseModel):
    request_id: Optional[str]
    model_version: str
    raw_probability: float
    screening_threshold: float
    screening_flag: bool
    calibrated_probability: float
    risk_band: str
    non_diagnostic_message: str
    top_explanation_features: List[ExplanationFeature]
    feature_count_used: int
    blocked_inputs_checked: bool
    warnings: List[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    feature_count: int
    model_version: str


class ModelLockResponse(BaseModel):
    lock_status: str
    active_model: Dict
    active_backend_sources_only: List[str]
