
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api.schemas import Transaction
from api.predict import predict_and_store
from db.database import initialize_database


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="AI Risk & Anomaly Detection Platform",
    description=(
        "Transaction anomaly detection API using Isolation Forest "
        "with optional SHAP explanations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)


@app.get("/", include_in_schema=False)
def root():
    dashboard_file = STATIC_DIR / "index.html"

    if not dashboard_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Dashboard file not found.",
        )

    return FileResponse(dashboard_file)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(tx: Transaction):
    try:
        return predict_and_store(tx.model_dump())

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
