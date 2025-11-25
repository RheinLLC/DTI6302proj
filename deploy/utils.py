# deploy/utils.py
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import tensorflow as tf
import uuid
from datetime import datetime, timezone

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
    针对已训练模型的特定结构构造输入：
    - 数值输入 (14维): [10个基础特征] + [OS, Browser, Region, TrafficType] (作为数值)
    - 类别输入: Month, VisitorType, Weekend
    """
    # 1. 构造 14 维数值向量 (Base 10 + Int Cats 4)
    # 顺序必须与训练时保持一致
    num_values = [
        float(raw["Administrative"]),
        float(raw["Administrative_Duration"]),
        float(raw["Informational"]),
        float(raw["Informational_Duration"]),
        float(raw["ProductRelated"]),
        float(raw["ProductRelated_Duration"]),
        float(raw["BounceRates"]),
        float(raw["ExitRates"]),
        float(raw["PageValues"]),
        float(raw["SpecialDay"]),
        # 以下 4 个在你的模型里被当成数值特征
        float(raw["OperatingSystems"]),
        float(raw["Browser"]),
        float(raw["Region"]),
        float(raw["TrafficType"]),
    ]

    # 转为 Tensor, Shape: (1, 14)
    num_inputs_tensor = tf.convert_to_tensor([num_values], dtype=tf.float32)

    # 2. 辅助函数：字符串转 Tensor
    def to_tf_str(val):
        return tf.convert_to_tensor([[str(val)]], dtype=tf.string)

    # 3. 构造输入字典（只包含模型真正需要的 keys）
    inputs = {
        "num_inputs": num_inputs_tensor,
        "Month_inp":       to_tf_str(raw["Month"]),
        "VisitorType_inp": to_tf_str(raw["VisitorType"]),
        "Weekend_inp":     to_tf_str(raw["Weekend"]),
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
