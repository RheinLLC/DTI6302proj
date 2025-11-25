import os
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import tensorflow as tf

# -----------------------
# 模型加载
# -----------------------

BASE_DIR = Path(__file__).resolve().parent.parent  # DTI6302proj 根目录
MODEL_DIR = BASE_DIR / "models" / "saved_model"
MODEL_PATH = MODEL_DIR / "online_shoppers_emb.keras"

_model = None  # 全局缓存

def load_model() -> tf.keras.Model:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        _model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[INFO] Keras model loaded from: {MODEL_PATH}")
    return _model

# -----------------------
# 原始输入 → 模型输入 (针对你现有的模型结构适配)
# -----------------------

def build_model_inputs(raw: Dict[str, Any]):
    """
    针对已训练模型的特定结构构造输入：
    - 数值输入 (14维): [10个基础特征] + [OS, Browser, Region, Traffic] (作为数值)
    - 类别输入: Month, VisitorType, Weekend
    """
    
    # 1. 构造 14 维数值向量 (Base 10 + Int Cats 4)
    # 这里的顺序非常关键，必须还原训练时的顺序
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
        # 注意：以下4个在你的模型里被当成了数值特征训练
        float(raw["OperatingSystems"]),
        float(raw["Browser"]),
        float(raw["Region"]),
        float(raw["TrafficType"])
    ]
    
    # 转为 Tensor, Shape: (1, 14)
    num_inputs_tensor = tf.convert_to_tensor([num_values], dtype=tf.float32)

    # 2. 辅助函数：字符串转 Tensor
    def to_tf_str(val):
        return tf.convert_to_tensor([[str(val)]], dtype=tf.string)

    # 3. 构造输入字典
    # 只包含模型真正需要的 keys
    inputs = {
        "num_inputs": num_inputs_tensor,
        "Month_inp":            to_tf_str(raw["Month"]),
        "VisitorType_inp":      to_tf_str(raw["VisitorType"]),
        "Weekend_inp":          to_tf_str(raw["Weekend"]),
    }

    return inputs

# -----------------------
# 预测函数
# -----------------------

def predict_proba_from_raw(raw: Dict[str, Any]) -> float:
    model = load_model()
    model_inputs = build_model_inputs(raw)
    
    # 预测
    y_prob = model.predict(model_inputs, verbose=0)
    return float(y_prob[0, 0])


# -----------------------
# Monitoring / Logging
# -----------------------

# 日志目录与文件，统一放在项目根下的 monitoring/logs 下
LOG_DIR = BASE_DIR / "monitoring" / "logs"
LOG_FILE = LOG_DIR / "online_shoppers_predictions.jsonl"


def log_prediction_record(record: Dict[str, Any]) -> None:
    """
    将单条预测记录以 JSON 行格式追加到日志文件中。

    record 需要是可 JSON 序列化的字典。
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def predict_with_logging_from_raw(
    raw: Dict[str, Any],
    threshold: float,
    model_version: str = "v1.0.0",
) -> Dict[str, Any]:
    """
    一站式：原始字段 -> 预测 -> 记录监控日志。

    返回的字典可以直接给 FastAPI 使用。
    """
    import time
    from datetime import datetime, timezone
    import uuid

    start_time = time.time()

    # 使用已有的概率预测函数，保持逻辑单一
    proba = predict_proba_from_raw(raw)
    label = int(proba >= threshold)

    latency_ms = (time.time() - start_time) * 1000.0
    request_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    record: Dict[str, Any] = {
        "timestamp": timestamp,
        "request_id": request_id,
        "model_version": model_version,
        "features_raw": raw,       # 原始特征，方便做 data drift / quality 分析
        "threshold": threshold,
        "label": label,
        "probability": proba,
        "latency_ms": latency_ms,
        # "true_label": None,      # 将来可以在离线阶段补充真实标签
    }

    # 写日志，用于后续 Evidently / whylogs 做监控
    log_prediction_record(record)

    # 同时返回给上层（FastAPI）
    return {
        "request_id": request_id,
        "timestamp": timestamp,
        "model_version": model_version,
        "label": label,
        "probability": proba,
        "threshold": threshold,
        "latency_ms": latency_ms,
    }