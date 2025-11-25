# src/preprocessing.py
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


# 原始 CSV 路径默认放在 data/ 目录
DEFAULT_DATA_PATH = os.path.join("data", "online_shoppers_intention.csv")

# 整数编码但语义是“类别”的列
INT_CATEGORICAL_COLS = ["OperatingSystems", "Browser", "Region", "TrafficType"]

# 明确为数值列的原始特征（后面会在这基础上扩展衍生特征）
BASE_NUM_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]


def load_raw_dataset(path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """读取原始 CSV 数据集。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    return df


def enforce_schema_and_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    规范列的类型 & 角色：
    - 将 INT_CATEGORICAL_COLS 转为 string，作为类别输入
    - 保证所有类别列为 string，方便后续 StringLookup
    """
    df = df.copy()

    # 把 int 编码的类别列先转为 string
    for col in INT_CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype("string")

    # 将布尔列也安全转成 string（方便统一处理）
    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype("string")

    # 统一把 object 列也视为 string
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("string")

    return df


def compute_derived_features(row):
    """
    给单条记录计算与 add_derived_features 相同的派生特征。
    row 可以是 dict 或 pandas.Series。
    """
    admin = float(row["Administrative"])
    info = float(row["Informational"])
    prod = float(row["ProductRelated"])

    admin_dur = float(row["Administrative_Duration"])
    info_dur  = float(row["Informational_Duration"])
    prod_dur  = float(row["ProductRelated_Duration"])

    total_pages = admin + info + prod
    total_duration = admin_dur + info_dur + prod_dur
    duration_per_page = total_duration / (total_pages + 1e-3)

    return total_pages, total_duration, duration_per_page


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    批量版本：对 DataFrame 中所有行添加派生特征列。
    """
    df = df.copy()

    df["TotalPages"] = (
        df["Administrative"] + df["Informational"] + df["ProductRelated"]
    )

    df["TotalDuration"] = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )

    df["DurationPerPage"] = df["TotalDuration"] / (df["TotalPages"] + 1e-3)

    return df



def handle_missing_and_outliers(
    df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]
) -> pd.DataFrame:
    """
    统一处理缺失值和数值异常：
    - 类别列：缺失填充为 "NA"
    - 数值列：缺失填充为中位数
    - Duration 类列：做 99% 分位截断，减小极端值影响
    """
    df = df.copy()

    # 类别列：缺失填充为统一标记
    for col in cat_cols:
        df[col] = df[col].astype("string").fillna("NA")

    # 数值列：缺失填充为中位数
    for col in num_cols:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    # 对几个 Duration 列进行上截断
    duration_cols = [
        "Administrative_Duration",
        "Informational_Duration",
        "ProductRelated_Duration",
        "TotalDuration",
    ]
    for col in duration_cols:
        if col in df.columns:
            upper = df[col].quantile(0.99)
            df[col] = df[col].clip(upper=upper)

    return df


def split_train_val_test(
    X: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
):
    """
    先划分 train/test，再从 train 中划出 val。
    test_size: 整体中 test 的比例
    val_size: 期望在 "整体" 中的 val 比例（例如 0.2）
    """
    # 先整体 train/test 划分
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 再从 train_full 中划出 val
    val_size_rel = val_size / (1.0 - test_size)  # 相对 train_full 的比例
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size_rel,
        random_state=random_state,
        stratify=y_train_full,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_tf_input_dict(
    X_df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]
) -> Dict[str, tf.Tensor]:
    """
    将 pandas DataFrame 转为 Keras 多输入模型需要的 dict:
    {
        "num_inputs": <float32 tensor of shape (N, len(num_cols))>,
        "<cat>_inp":  <string tensor of shape (N, 1)>,
        ...
    }
    """
    # 数值特征
    num_array = X_df[num_cols].to_numpy(dtype=np.float32)
    inputs = {
        "num_inputs": tf.convert_to_tensor(num_array, dtype=tf.float32),
    }

    # 类别特征
    for col in cat_cols:
        arr = (
            X_df[col]
            .astype("string")
            .fillna("NA")
            .to_numpy()
            .reshape(-1, 1)
        )
        inputs[f"{col}_inp"] = tf.convert_to_tensor(arr, dtype=tf.string)

    return inputs


def prepare_data(
    path: str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
):
    """
    整个自动化数据预处理管道入口：
    ...
    """
    df = load_raw_dataset(path)

    # === 1) 先拆出目标列 Revenue，避免后面类型转换把它搞坏 ===
    if "Revenue" not in df.columns:
        raise KeyError("Expected 'Revenue' column as target")

    y_raw = df["Revenue"]

    # 兼容 bool / string / 0/1 三种常见情况
    if y_raw.dtype == "bool":
        y_all = y_raw.astype(int).to_numpy()
    else:
        # 比如 "True"/"False" 或 "TRUE"/"FALSE"
        y_all = (
            y_raw.astype("string")
            .str.lower()
            .map(lambda v: 1 if v == "true" else 0)
            .to_numpy()
        )

    # 特征部分单独拿出来
    X_all = df.drop(columns=["Revenue"])

    # === 2) 对特征部分做 schema & 类型规范化 ===
    X_all = enforce_schema_and_types(X_all)

    # === 后面保持不变 ===
    # 添加派生特征
    X_all = add_derived_features(X_all)

    # 初步区分数值 & 类别列
    cat_cols = X_all.select_dtypes(
        include=["object", "bool", "string"]
    ).columns.tolist()
    num_cols = X_all.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # 把新加的 TotalPages / TotalDuration / DurationPerPage 也视为数值列
    for extra_col in ["TotalPages", "TotalDuration", "DurationPerPage"]:
        if extra_col in X_all.columns and extra_col not in num_cols:
            num_cols.append(extra_col)

    # 缺失/异常处理
    X_all = handle_missing_and_outliers(X_all, num_cols, cat_cols)

    # 划分 train / val / test
    (
        X_train_df,
        X_val_df,
        X_test_df,
        y_train,
        y_val,
        y_test,
    ) = split_train_val_test(
        X_all,
        y_all,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    # 计算 class_weight，减缓类不平衡问题
    classes = np.array([0, 1])
    cw = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train
    )
    class_weight = {0: cw[0], 1: cw[1]}

    # 构造 dict-of-tensors
    train_inputs = build_tf_input_dict(X_train_df, num_cols, cat_cols)
    val_inputs = build_tf_input_dict(X_val_df, num_cols, cat_cols)
    test_inputs = build_tf_input_dict(X_test_df, num_cols, cat_cols)

    return {
        "train_inputs": train_inputs,
        "val_inputs": val_inputs,
        "test_inputs": test_inputs,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "X_train_df": X_train_df,
        "X_test_df": X_test_df,
        "class_weight": class_weight,
    }