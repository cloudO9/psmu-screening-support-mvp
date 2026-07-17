from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import HealthResponse, ModelLockResponse, PredictionRequest, PredictionResponse
from .model_service import ModelService, get_model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model_service()
    yield


app = FastAPI(
    title="PSMU Screening Support API",
    version="1.1.0",
    description="Backend API for the locked final CatBoost PSMU screening-support model.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "service": "PSMU Screening Support API",
        "model": "final_tuned_catboost_run22",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health(service: ModelService = Depends(get_model_service)):
    return HealthResponse(
        status="ok",
        model_loaded=bool(service.lock_verification.get("verified")),
        feature_count=len(service.feature_order),
        model_version=service.model_version,
    )


@app.get("/model-lock", response_model=ModelLockResponse)
def model_lock(service: ModelService = Depends(get_model_service)):
    active_model = dict(service.model_lock.get("active_final_model", {}))
    active_model["integrity_verified"] = bool(service.lock_verification.get("verified"))
    active_model["verified_artifact_count"] = int(
        service.lock_verification.get("verified_artifact_count", 0)
    )
    return ModelLockResponse(
        lock_status=service.model_lock.get("lock_status", "unknown"),
        active_model=active_model,
        active_backend_sources_only=service.model_lock.get("active_backend_sources_only", []),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, service: ModelService = Depends(get_model_service)):
    try:
        return service.predict(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="A required verified backend artefact is unavailable.")
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed because the verified backend could not complete the request.")
