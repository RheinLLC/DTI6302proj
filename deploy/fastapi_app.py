# deploy/fastapi_app.py

from typing import Dict, Any
import os

from fastapi import FastAPI
from contextlib import asynccontextmanager
from deploy.utils import predict_with_logging_from_raw, load_model # 注意：deploy.utils

MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ======= Startup =======
    load_model()
    print("[INFO] Model loaded at startup.")
    yield
    # ======= Shutdown =======
    print("[INFO] FastAPI shutdown.")


app = FastAPI(
    title="Online Shoppers Intention API",
    description="Predict purchase intention from raw session features.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {"message": "Online Shoppers Intention API. Go to /docs for Swagger UI."}


@app.post("/predict")
def predict(body: dict):
    raw = dict(body)
    threshold = float(raw.pop("threshold", 0.5))

    result = predict_with_logging_from_raw(
        raw=raw,
        threshold=threshold,
        model_version=MODEL_VERSION,
    )

    return {
        "probability": result["probability"],
        "label": result["label"],
        "threshold": result["threshold"],
        "request_id": result["request_id"],
        "latency_ms": result["latency_ms"],
        "model_version": result["model_version"],
        "timestamp": result["timestamp"],
    }
