const validationContract = {
  "contract_name": "psmu_questionnaire_validation_contract",
  "contract_version": "1.1.0",
  "model_version": "final_tuned_catboost_run22",
  "age_scope": {
    "allowed_values": [
      15,
      16,
      17,
      18,
      19
    ],
    "reason": "The locked model training data contains ages 15 to 22, but the MVP is adolescent-focused. Ages 15 to 19 are both represented in training, validation and test data and remain within the intended adolescent scope. Ages 10 to 14 are absent from the model data, while ages 20 to 22 are outside the intended MVP scope and are sparsely represented."
  },
  "internet_hour_values": [
    0,
    0.5,
    1,
    2.5,
    4.5,
    6
  ],
  "sns_day_code_to_days": {
    "1": 0,
    "2": 1,
    "3": 2,
    "4": 3,
    "5": 4,
    "6": 5,
    "7": 6,
    "8": 7
  },
  "sns_hour_code_to_hours": {
    "1": 0,
    "2": 0.5,
    "3": 1,
    "4": 2.5,
    "5": 4.5,
    "6": 6
  },
  "fields": {
    "age": {
      "category": "integer_count",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        15,
        16,
        17,
        18,
        19
      ]
    },
    "gender": {
      "category": "categorical_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2
      ]
    },
    "weekday_internet_sum": {
      "category": "integer_count",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        0,
        1,
        2,
        3,
        4
      ],
      "meaning": "Count of Monday to Thursday internet-use days, matching C37_weekday_sum in the source dataset."
    },
    "weekend_internet_sum": {
      "category": "integer_count",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        0,
        1,
        2,
        3
      ],
      "meaning": "Count of Friday to Sunday internet-use days, matching C37_weekend_sum in the source dataset."
    },
    "weekday_internet_hours": {
      "category": "categorical_numeric_value",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        0,
        0.5,
        1,
        2.5,
        4.5,
        6
      ]
    },
    "weekend_internet_hours": {
      "category": "categorical_numeric_value",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        0,
        0.5,
        1,
        2.5,
        4.5,
        6
      ]
    },
    "sns_days_last_week": {
      "category": "categorical_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8
      ]
    },
    "sns_hours_last_30_days": {
      "category": "categorical_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4,
        5,
        6
      ]
    },
    "RSES1": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES2": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES3": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES4": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES5": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES6": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES7": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES8": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES9": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "RSES10": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "CESD1": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "CESD2": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "CESD3": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "CESD4": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "CESD5": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "CESD6": {
      "category": "likert_code",
      "user_entered": true,
      "required": true,
      "allowed_values": [
        1,
        2,
        3,
        4
      ]
    },
    "weekly_internet_time": {
      "category": "derived_numeric",
      "user_entered": false,
      "required": false,
      "minimum": 0,
      "maximum": 42,
      "formula": "weekday_internet_sum * weekday_internet_hours + weekend_internet_sum * weekend_internet_hours"
    },
    "internet_use": {
      "category": "derived_binary",
      "user_entered": false,
      "required": false,
      "allowed_values": [
        0,
        1
      ],
      "formula": "1 when weekly_internet_time > 0, otherwise 0"
    },
    "weekly_sns_time": {
      "category": "derived_numeric",
      "user_entered": false,
      "required": false,
      "minimum": 0,
      "maximum": 42,
      "formula": "sns_day_code_to_days[sns_days_last_week] * sns_hour_code_to_hours[sns_hours_last_30_days]"
    },
    "sns_use": {
      "category": "derived_binary",
      "user_entered": false,
      "required": false,
      "allowed_values": [
        0,
        1
      ],
      "formula": "1 when weekly_sns_time > 0, otherwise 0"
    }
  },
  "cross_field_rules": [
    {
      "id": "weekday_internet_alignment",
      "rule": "weekday_internet_sum == 0 if and only if weekday_internet_hours == 0",
      "message": "Monday to Thursday internet-use days and typical hours must both indicate no use, or both indicate some use."
    },
    {
      "id": "weekend_internet_alignment",
      "rule": "weekend_internet_sum == 0 if and only if weekend_internet_hours == 0",
      "message": "Friday to Sunday internet-use days and typical hours must both indicate no use, or both indicate some use."
    },
    {
      "id": "sns_none_alignment",
      "rule": "sns_days_last_week == 1 if and only if sns_hours_last_30_days == 1",
      "message": "Social media days and social media time must both be set to None, or both indicate some use."
    },
    {
      "id": "no_sns_total_vs_internet_total_ordering_rule",
      "rule": "Do not require weekly_sns_time <= weekly_internet_time.",
      "message": "The source dataset derives general internet time and social media time from separate questionnaire items, so no ordering constraint is applied."
    }
  ]
};

export default validationContract;
