import os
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