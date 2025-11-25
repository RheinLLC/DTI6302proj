import json
from pathlib import Path
from typing import List

import pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset
from evidently.metrics import (
    ColumnCount,
    RowCount,
    EmptyRowsCount,
    EmptyColumnsCount,
    DuplicatedRowCount,
    DuplicatedColumnsCount,
    DatasetMissingValueCount,
    MissingValueCount,
    UniqueValueCount,
    MinValue,
    MaxValue,
    MeanValue,
    StdValue,
    DriftedColumnsCount,
    ValueDrift,
)

# ------------ 路径配置 ------------

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_CSV = BASE_DIR / "data" / "online_shoppers_intention.csv"
LOG_FILE = BASE_DIR / "monitoring" / "logs" / "online_shoppers_predictions.jsonl"
REPORT_FILE = BASE_DIR / "monitoring" / "reports" / "evidently_report.html"


# ------------ 1. 读取参考数据（训练集 reference） ------------

def load_reference() -> pd.DataFrame:
    """
    使用训练集 CSV 作为 reference，仅保留特征列。
    """
    df = pd.read_csv(TRAIN_CSV)

    # 训练集里的目标列名是 Revenue，这里只做数据漂移监控，所以先丢掉
    if "Revenue" in df.columns:
        df = df.drop(columns=["Revenue"])

    return df


# ------------ 2. 读取当前线上数据（JSONL current） ------------

def load_current() -> pd.DataFrame:
    """
    从 JSONL 日志文件中读取 current data。
    日志示例:
    {
      "timestamp": "...",
      "request_id": "...",
      "model_version": "v1.0.0",
      "features_raw": {  <-- 我们要的特征
         ...
      },
      "threshold": 0.5,
      "label": 1,                # 当前实现中是“预测标签”
      "probability": 0.8664,     # 预测概率
      "latency_ms": 176.44
    }
    这里只把 features_raw 展开成一行 DataFrame，用于 data drift 监控。
    （如果后续要监控 latency / prob 也可以一并加进来）
    """
    records = []

    with LOG_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            rec = json.loads(line)

            # 只展开 features_raw 部分（和训练集一行的字段基本一致）
            raw = rec["features_raw"].copy()

            # 如果你想后面监控输出分布，也可以顺便把 prob/latency 加进来：
            raw["_pred_label"] = rec.get("label")
            raw["_pred_proba"] = rec.get("probability")
            raw["_latency_ms"] = rec.get("latency_ms")

            records.append(raw)

    if not records:
        raise RuntimeError(f"No records found in log file: {LOG_FILE}")

    return pd.DataFrame(records)


# ------------ 3. 对齐列 & 统一数据类型 ------------

NUMERIC_FEATURES: List[str] = [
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

CATEGORICAL_FEATURES: List[str] = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


def align_columns_and_dtypes(
    reference: pd.DataFrame, current: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    1）取参考数据和当前数据的交集列（防止某一侧多/少列）
    2）显式统一数值/类别列的数据类型，避免 Evidently 误判
    """
    ref_cols = set(reference.columns)
    cur_cols = set(current.columns)
    common_cols = sorted(ref_cols & cur_cols)

    if ref_cols != cur_cols:
        missing_in_current = ref_cols - cur_cols
        missing_in_reference = cur_cols - ref_cols
        if missing_in_current:
            print("[WARN] Columns missing in current data:", missing_in_current)
        if missing_in_reference:
            print("[WARN] Columns missing in reference data:", missing_in_reference)
        print("[INFO] Using intersection of columns for monitoring:", common_cols)

    reference = reference[common_cols].copy()
    current = current[common_cols].copy()

    # 显式统一类型：数值列 -> float，类别列 -> string
    num_cols = [c for c in NUMERIC_FEATURES if c in common_cols]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in common_cols]

    for df in (reference, current):
        # 数值列
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # 类别列统一为 string（包括 bool / int 编码的类别）
        for col in cat_cols:
            df[col] = df[col].astype("string")

    return reference, current, common_cols


# ------------ 4. 构建 Evidently Report（DataDefinition 版本） ------------

def build_report() -> Report:
    metrics = [
        # --- 数据集整体情况 ---
        ColumnCount(),
        RowCount(),
        EmptyRowsCount(),
        EmptyColumnsCount(),
        DuplicatedRowCount(),
        DuplicatedColumnsCount(),
        DatasetMissingValueCount(),

        # --- 数据质量：关键列 ---
        MissingValueCount(column="BounceRates"),
        MissingValueCount(column="ExitRates"),
        UniqueValueCount(column="Month"),
        UniqueValueCount(column="VisitorType"),
        MinValue(column="Administrative"),
        MaxValue(column="Administrative"),
        MeanValue(column="Administrative_Duration"),
        StdValue(column="Administrative_Duration"),

        # --- 数据漂移：整体 + 核心特征 ---
        DataDriftPreset(),         # 会对所有列做漂移检测
        DriftedColumnsCount(),

        ValueDrift(column="BounceRates"),
        ValueDrift(column="ExitRates"),
        ValueDrift(column="PageValues"),
        ValueDrift(column="Month"),
        ValueDrift(column="VisitorType"),
    ]

    # include_tests=True 会顺带生成简单的“通过/失败”测试视图
    return Report(metrics=metrics, include_tests=True)


def main() -> None:
    # 1）加载 reference / current
    reference_raw = load_reference()
    current_raw = load_current()

    # 2）对齐列 & 统一类型
    reference, current, common_cols = align_columns_and_dtypes(
        reference_raw, current_raw
    )

    # 3）构建 DataDefinition（显式告诉 Evidently 哪些是数值/类别列）
    num_cols = [c for c in NUMERIC_FEATURES if c in common_cols]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in common_cols]

    data_def = DataDefinition(
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
        # 这里只做 data drift，不设置 classification/regression 任务
    )

    # 4）包装成 Evidently Dataset
    ref_dataset = Dataset.from_pandas(reference, data_definition=data_def)
    cur_dataset = Dataset.from_pandas(current, data_definition=data_def)

    # 5）运行 Report
    report = build_report()
    # run() 会返回一个“结果对象”，真正带有保存方法的是它
    eval_result = report.run(reference_data=ref_dataset, current_data=cur_dataset)

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    eval_result.save_html(str(REPORT_FILE))
    print(f"[INFO] Evidently report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
