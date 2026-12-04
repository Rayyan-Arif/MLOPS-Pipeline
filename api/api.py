from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pandas import io
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from src.helper import load_latest_model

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
    app.state.cls_model = load_latest_model("classification_model")
    app.state.reg_model = load_latest_model("regression_model")
    app.state.ts_model = load_latest_model("timeseries_model")
    yield


app = FastAPI(title="Retail Fast API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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


@app.post("/predict/upload/{model_type}")
async def predict_from_file(
    model_type: Literal["classification", "regression", "timeseries"],
    file: UploadFile = File(...),
):
    filename = (file.filename or "").lower()
    raw_bytes = await file.read()

    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
    elif filename.endswith(".json"):
        parsed = json.loads(raw_bytes.decode("utf-8"))
        df = pd.DataFrame(parsed if isinstance(parsed, list) else [parsed])
    else:
        raise HTTPException(status_code=400, detail="Upload a .csv or .json file.")

    if model_type == "classification":
        required = CLASSIFICATION_FEATURES
    elif model_type == "regression":
        required = REGRESSION_FEATURES
    else:
        required = TIMESERIES_FEATURES

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {missing}")

    features = df[required]

    if model_type == "classification":
        probs = app.state.cls_model.predict_proba(features)[:, 1]
        preds = [
            {
                "is_cancelled": int(p >= CANCEL_THRESHOLD),
                "cancel_probability": round(float(p), 4),
            }
            for p in probs
        ]
    elif model_type == "regression":
        raw_preds = app.state.reg_model.predict(features)
        preds = [{"predicted_line_revenue": round(float(v), 2)} for v in raw_preds]
    else:
        raw_preds = app.state.ts_model.predict(features)
        preds = [{"predicted_daily_revenue": round(float(v), 2)} for v in raw_preds]

    return {"model": model_type, "count": len(preds), "predictions": preds}

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")