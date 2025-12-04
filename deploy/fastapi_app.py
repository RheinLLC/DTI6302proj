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
    # These are treated as numerical features in the model, but can be received as strings "2" / "3"# noqa: E501
    OperatingSystems: str
    Browser: str
    Region: str
    TrafficType: str
    VisitorType: str
    Weekend: bool

    # Optional: ground truth label (0/1) for performance monitoring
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
    y_true = data.pop("y_true", None)  # Extract label from body, rest are features

    result = predict_and_log(data, y_true=y_true)

    # Directly forward the result from utils to the frontend
    return result
