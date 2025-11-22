# deploy/fastapi_app.py

from typing import Dict, Any

from fastapi import FastAPI
from deploy.utils import predict_proba_from_raw  # 注意：deploy.utils

app = FastAPI(
    title="Online Shoppers Intention API",
    description="Predict purchase intention from raw session features.",
    version="1.0.0",
)


@app.get("/")
def root():
    return {"message": "Online Shoppers Intention API. Go to /docs for Swagger UI."}


@app.post("/predict")
def predict(body: Dict[str, Any]):
    """
    接收一条原始记录（跟 CSV 一行一样的字段），返回概率和二分类标签。
    """
    prob = predict_proba_from_raw(body)
    threshold = 0.5
    label = int(prob >= threshold)
    return {
        "probability": prob,
        "label": label,
        "threshold": threshold,
    }
