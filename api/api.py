from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODELS_DIR = Path("models")
CANCEL_THRESHOLD = 0.25

CLASSIFICATION_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "stock_tx_count",
    "stock_avg_price",
]
REGRESSION_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "stock_tx_count",
    "stock_avg_price",
]
TIMESERIES_FEATURES = [
    "day_of_week",
    "month",
    "lag_1d",
    "lag_7d",
]


class TransactionFeatures(BaseModel):
    hour: int
    day_of_week: int
    month: int
    stock_tx_count: float
    stock_avg_price: float


class TimeSeriesFeatures(BaseModel):
    day_of_week: int
    month: int
    lag_1d: float
    lag_7d: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cls_model = joblib.load(MODELS_DIR / "classification_model.joblib")
    app.state.reg_model = joblib.load(MODELS_DIR / "regression_model.joblib")
    app.state.ts_model = joblib.load(MODELS_DIR / "timeseries_model.joblib")
    yield


app = FastAPI(title="Retail Fast API", lifespan=lifespan)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict/classification")
def predict_classification(payload: TransactionFeatures) -> dict[str, float | int]:
    row = pd.DataFrame([payload.model_dump()])[CLASSIFICATION_FEATURES]
    prob = float(app.state.cls_model.predict_proba(row)[0, 1])
    pred = int(prob >= CANCEL_THRESHOLD)
    return {
        "is_cancelled": pred,
        "cancel_probability": round(prob, 4),
        "threshold": CANCEL_THRESHOLD,
    }


@app.post("/predict/regression")
def predict_regression(payload: TransactionFeatures) -> dict[str, float]:
    row = pd.DataFrame([payload.model_dump()])[REGRESSION_FEATURES]
    pred = float(app.state.reg_model.predict(row)[0])
    return {"predicted_line_revenue": round(pred, 2)}


@app.post("/predict/timeseries")
def predict_timeseries(payload: TimeSeriesFeatures) -> dict[str, float]:
    row = pd.DataFrame([payload.model_dump()])[TIMESERIES_FEATURES]
    pred = float(app.state.ts_model.predict(row)[0])
    return {"predicted_daily_revenue": round(pred, 2)}