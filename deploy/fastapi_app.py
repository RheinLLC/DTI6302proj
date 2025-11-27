# deploy/fastapi_app.py

from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from deploy.utils import predict_and_log

app = FastAPI(
    title="Online Shoppers Intention API",
    description="Predict purchase intention from raw session features.",
    version="1.0.0",
)


class OnlineShoppersInput(BaseModel):
    Administrative: float
    Administrative_Duration: float
    Informational: float
    Informational_Duration: float
    ProductRelated: float
    ProductRelated_Duration: float
    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float
    Month: str
    # 这几个在模型里当成数值特征用，但这里仍可以接收字符串 "2" / "3"
    OperatingSystems: str
    Browser: str
    Region: str
    TrafficType: str
    VisitorType: str
    Weekend: bool

    # 可选：真实标签（0/1），用于性能监控
    y_true: Optional[int] = None


@app.get("/")
def root():
    return {"message": "Online Shoppers Intention API. Go to /docs for Swagger UI."}


@app.post("/predict")
def predict(body: OnlineShoppersInput):
    """
    - Receive a record from Swagger UI
    - Use utils.predict_and_log to predict and log to jsonl
    - Return the prediction result
    """
    data = body.model_dump()
    y_true = data.pop("y_true", None)  # 从 body 中拿出标签，其余都是特征

    result = predict_and_log(data, y_true=y_true)

    # 直接把 utils 返回的结果转发给前端
    return result
