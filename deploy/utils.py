# deploy/utils.py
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
# 路径 & 全局配置
# -----------------------

# 项目根目录（DTI6302proj）
BASE_DIR = Path(__file__).resolve().parent.parent

# 模型路径
MODEL_DIR = BASE_DIR / "models" / "saved_model"
MODEL_PATH = MODEL_DIR / "online_shoppers_emb.keras"

# 日志路径
LOG_DIR = BASE_DIR / "monitoring" / "logs"
LOG_FILE = LOG_DIR / "online_shoppers_predictions.jsonl"

# 模型版本 & 阈值：从环境变量读取，方便后续重训/多版本
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")
DEFAULT_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))

# 全局模型缓存
_model: Optional[tf.keras.Model] = None


# -----------------------
# 模型加载
# -----------------------


def load_model() -> tf.keras.Model:
    """
    懒加载 Keras 模型，并做一次全局缓存。
    """
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        _model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[INFO] Keras model loaded from: {MODEL_PATH} (version={MODEL_VERSION})")
    return _model


# -----------------------
# 原始输入 → 模型输入
# -----------------------


def build_model_inputs(raw: Dict[str, Any]):
    """
    Build model inputs consistent with the training pipeline:

    - Numerical input (13 dims): 10 base features +
      [TotalPages, TotalDuration, DurationPerPage]

    - Categorical inputs: Month, OperatingSystems, Browser,
      Region, TrafficType, VisitorType, Weekend
    """

    # 1. 基础数值特征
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

    # 2. 和训练时一致地计算派生特征
    # compute_derived_features(row) 接受 dict 或 Series
    total_pages, total_duration, duration_per_page = compute_derived_features(raw)

    # 3. 数值特征顺序要和 num_cols 一致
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

    # 4. 辅助函数：转成 string Tensor
    def to_tf_str(val):
        return tf.convert_to_tensor([[str(val)]], dtype=tf.string)

    # 5. 构造输入字典，key 名必须和模型 Input 对齐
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
# 日志记录函数
# -----------------------


def log_prediction_record(record: Dict[str, Any]) -> None:
    """
    将一条预测记录追加写入 jsonl 日志，用于后续 Evidently 监控。
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# -----------------------
# 预测 + logging（供 FastAPI 调用）
# -----------------------


def predict_and_log(
    raw: Dict[str, Any],
    y_true: Optional[int] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    - 使用已加载模型对一条 raw 特征做预测
    - 记录 jsonl 日志（包含 features_raw / y_true / 预测结果 / latency 等）
    - 返回给上层一个响应 dict（FastAPI 直接 return 即可）
    """
    thr = float(threshold) if threshold is not None else DEFAULT_THRESHOLD

    # 1. 计时（latency）
    start = time.perf_counter()

    # 2. 构造模型输入并预测
    model = load_model()
    model_inputs = build_model_inputs(raw)
    y_prob = model.predict(model_inputs, verbose=0)
    proba = float(y_prob[0, 0])

    # 3. 预测标签
    label = int(proba >= thr)

    # 4. 计算耗时
    latency_ms = (time.perf_counter() - start) * 1000.0

    # 5. 元信息
    timestamp = datetime.now(timezone.utc).isoformat()
    request_id = str(uuid.uuid4())

    # 6. 构造日志记录（features_raw + 元信息 + 模型输出）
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

    # 7. 写入 jsonl
    log_prediction_record(record)

    # 8. 返回给 FastAPI 的响应（前端不需要 features_raw）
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
# 保留原来的“只返回概率”的接口（不 logging）
# -----------------------


def predict_proba_from_raw(raw: Dict[str, Any]) -> float:
    """
    如果你在别的地方只想拿概率、不想写日志，可以调用这个函数。
    它不会写 jsonl，只做一次预测。
    """
    model = load_model()
    model_inputs = build_model_inputs(raw)
    y_prob = model.predict(model_inputs, verbose=0)
    return float(y_prob[0, 0])
