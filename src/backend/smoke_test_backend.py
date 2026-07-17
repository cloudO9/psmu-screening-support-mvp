import json

from .model_service import get_model_service
from .schemas import PredictionRequest


SAMPLE_REQUEST = {'request_id': 'local-smoke-test-001', 'model_version': 'final_tuned_catboost_run22', 'inputs': {'age': 16, 'gender': 1, 'weekday_internet_sum': 4, 'weekend_internet_sum': 3, 'weekday_internet_hours': 2.5, 'weekend_internet_hours': 4.5, 'sns_days_last_week': 8, 'sns_hours_last_30_days': 4, 'RSES1': 2, 'RSES2': 2, 'RSES3': 2, 'RSES4': 2, 'RSES5': 3, 'RSES6': 3, 'RSES7': 2, 'RSES8': 2, 'RSES9': 3, 'RSES10': 2, 'CESD1': 2, 'CESD2': 2, 'CESD3': 2, 'CESD4': 2, 'CESD5': 2, 'CESD6': 2}}


def main():
    service = get_model_service()
    request = PredictionRequest(**SAMPLE_REQUEST)
    response = service.predict(request)
    payload = response.model_dump()
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
