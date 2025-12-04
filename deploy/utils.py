import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import tensorflow as tf

from src.preprocessing import compute_derived_features

# -----------------------
# Paths & Global Configuration
# -----------------------

# Project root directory (DTI6302proj)
BASE_DIR = Path(__file__).resolve().parent.parent

# Model paths
MODEL_DIR = BASE_DIR / "models" / "saved_model"
MODEL_PATH = MODEL_DIR / "online_shoppers_emb.keras"

# Log paths
LOG_DIR = BASE_DIR / "monitoring" / "logs"
LOG_FILE = LOG_DIR / "online_shoppers_predictions.jsonl"

# Model version & threshold: read from environment variables for easy retraining/multi-version support # noqa: E501
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")
DEFAULT_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))

# Global model cache
_model: Optional[tf.keras.Model] = None


# -----------------------
# Model Loading
# -----------------------


def load_model() -> tf.keras.Model:
    """
    Lazy load Keras model with one-time global caching.
    """
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        _model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[INFO] Keras model loaded from: {MODEL_PATH} (version={MODEL_VERSION})")
    return _model


# -----------------------
# Raw Input → Model Input
# -----------------------


def build_model_inputs(raw: Dict[str, Any]):
    """
    Build model inputs consistent with the training pipeline:

    - Numerical input (13 dims): 10 base features +
      [TotalPages, TotalDuration, DurationPerPage]

    - Categorical inputs: Month, OperatingSystems, Browser,
      Region, TrafficType, VisitorType, Weekend
    """

    # 1. Base numerical features
    admin = float(raw["Administrative"])
    admin_dur = float(raw["Administrative_Duration"])
    info = float(raw["Informational"])
    info_dur = float(raw["Informational_Duration"])
    prod = float(raw["ProductRelated"])
    prod_dur = float(raw["ProductRelated_Duration"])
    bounce = float(raw["BounceRates"])
    exit_rate = float(raw["ExitRates"])
    page_values = float(raw["PageValues"])
    special_day = float(raw["SpecialDay"])

    # 2. Compute derived features consistent with training time
    # compute_derived_features(row) accepts dict or Series
    total_pages, total_duration, duration_per_page = compute_derived_features(raw)

    # 3. Numerical feature order must match num_cols
    num_values = [
        admin,
        admin_dur,
        info,
        info_dur,
        prod,
        prod_dur,
        bounce,
        exit_rate,
        page_values,
        special_day,
        total_pages,
        total_duration,
        duration_per_page,
    ]

    # (1, 13)
    num_inputs_tensor = tf.convert_to_tensor([num_values], dtype=tf.float32)

    # 4. Helper function: convert to string Tensor
    def to_tf_str(val):
        return tf.convert_to_tensor([[str(val)]], dtype=tf.string)

    # 5. Build input dictionary, keys must align with model Input
    inputs = {
        "num_inputs": num_inputs_tensor,
        "Month_inp": to_tf_str(raw["Month"]),
        "OperatingSystems_inp": to_tf_str(raw["OperatingSystems"]),
        "Browser_inp": to_tf_str(raw["Browser"]),
        "Region_inp": to_tf_str(raw["Region"]),
        "TrafficType_inp": to_tf_str(raw["TrafficType"]),
        "VisitorType_inp": to_tf_str(raw["VisitorType"]),
        "Weekend_inp": to_tf_str(raw["Weekend"]),
    }

    return inputs


# -----------------------
# Logging Functions
# -----------------------


def log_prediction_record(record: Dict[str, Any]) -> None:
    """
    Append a prediction record to jsonl log for subsequent Evidently monitoring.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# -----------------------
# Prediction + Logging (for FastAPI calls)
# -----------------------


def predict_and_log(
    raw: Dict[str, Any],
    y_true: Optional[int] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    - Predict on one raw feature using the loaded model
    - Log to jsonl (including features_raw / y_true / prediction results / latency, etc.) # noqa: E501
    - Return a response dict to the upper layer (FastAPI can return it directly)
    """
    thr = float(threshold) if threshold is not None else DEFAULT_THRESHOLD

    # 1. Time measurement (latency)
    start = time.perf_counter()

    # 2. Build model input and predict
    model = load_model()
    model_inputs = build_model_inputs(raw)
    y_prob = model.predict(model_inputs, verbose=0)
    proba = float(y_prob[0, 0])

    # 3. Prediction label
    label = int(proba >= thr)

    # 4. Calculate latency
    latency_ms = (time.perf_counter() - start) * 1000.0

    # 5. Metadata
    timestamp = datetime.now(timezone.utc).isoformat()
    request_id = str(uuid.uuid4())

    # 6. Build log record (features_raw + metadata + model output)
    record: Dict[str, Any] = {
        "timestamp": timestamp,
        "request_id": request_id,
        "model_version": MODEL_VERSION,
        "features_raw": raw,
        "threshold": thr,
        "label": label,
        "probability": proba,
        "latency_ms": latency_ms,
    }
    if y_true is not None:
        record["y_true"] = int(y_true)

    # 7. Write to jsonl
    log_prediction_record(record)

    # 8. Return response for FastAPI (frontend doesn't need features_raw)
    return {
        "request_id": request_id,
        "timestamp": timestamp,
        "model_version": MODEL_VERSION,
        "label": label,
        "probability": proba,
        "threshold": thr,
        "latency_ms": latency_ms,
        "y_true": y_true,
    }


# -----------------------
# Legacy interface: return probability only (no logging)
# -----------------------


def predict_proba_from_raw(raw: Dict[str, Any]) -> float:
    """
    If you only want probability elsewhere without writing logs, call this function.
    It does not write jsonl, only performs one prediction.
    """
    model = load_model()
    model_inputs = build_model_inputs(raw)
    y_prob = model.predict(model_inputs, verbose=0)
    return float(y_prob[0, 0])
