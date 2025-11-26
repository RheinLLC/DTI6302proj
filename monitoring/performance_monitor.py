# monitoring/performance_monitor.py

import sys
import json
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

from evidently import Report, DataDefinition, Dataset, BinaryClassification
from evidently.presets import ClassificationPreset, DataDriftPreset
from evidently.metrics import *

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
BASELINE_FILE = BASE_DIR / "monitoring" / "baseline" / "baseline.csv"
LOG_FILE = BASE_DIR / "monitoring" / "logs" / "online_shoppers_predictions.jsonl"
REPORT_FILE = BASE_DIR / "monitoring" / "reports" / "performance_report.html"
TRIGGER_FLAG = BASE_DIR / "monitoring" / "trigger" / "need_retrain.flag"

# 特征列定义（和训练/在线推理保持一致）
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


# 1. 读取 baseline（reference）
def load_reference() -> pd.DataFrame:
    if not BASELINE_FILE.exists():
        raise FileNotFoundError(f"Baseline file not found: {BASELINE_FILE}")
    df = pd.read_csv(BASELINE_FILE)
    return df


# 2. 从 jsonl 日志读取 current
def load_current() -> pd.DataFrame:
    if not LOG_FILE.exists():
        raise FileNotFoundError(f"Log file not found: {LOG_FILE}")

    records: List[Dict[str, Any]] = []

    with LOG_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            rec = json.loads(line)

            raw = rec["features_raw"].copy()

            # 对齐字段名：统一成 y_true / y_pred_label / y_pred_proba
            y_true = rec.get("y_true")
            y_pred_label = rec.get("y_pred_label", rec.get("label"))
            y_pred_proba = rec.get("y_pred_proba", rec.get("probability"))

            raw["y_true"] = y_true
            raw["y_pred_label"] = y_pred_label
            raw["y_pred_proba"] = y_pred_proba

            records.append(raw)

    if not records:
        raise RuntimeError(f"No records found in log file: {LOG_FILE}")

    df = pd.DataFrame(records)

    # 只保留有 y_true 的记录，才能做性能监控
    if "y_true" in df.columns:
        df = df[~pd.isna(df["y_true"])]

    if df.empty:
        raise RuntimeError(
            "[ERROR] Current logs contain no y_true. "
            "Please provide ground truth labels in /predict."
        )

    return df


# 3. 统一特征类型（数值/类别）
def cast_feature_dtypes(reference: pd.DataFrame, current: pd.DataFrame):
    # 只在两边都存在的特征上做类型转换
    common_num = [
        c for c in NUMERIC_FEATURES if c in reference.columns and c in current.columns
    ]
    common_cat = [
        c
        for c in CATEGORICAL_FEATURES
        if c in reference.columns and c in current.columns
    ]

    for df in (reference, current):
        for col in common_num:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in common_cat:
            df[col] = df[col].astype("string")

    return reference, current, common_num, common_cat


# 4. 构建 DataDefinition（带 BinaryClassification）
def build_data_definition(num_cols, cat_cols):
    definition = DataDefinition(
        classification=[
            BinaryClassification(
                target="y_true",
                prediction="y_pred_label",
                prediction_probas="y_pred_proba",
                pos_label=1,  # Revenue=1 作为正类
            )
        ],
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
    )
    return definition


# 5. 构建 Evidently Report（性能 + 漂移）
def build_report() -> Report:
    report = Report(
        metrics=[
            ClassificationPreset(),  # 性能指标：AUC, Accuracy, Precision/Recall, ROC 等
            DataDriftPreset(),  # 特征分布漂移（可选）
        ]
    )
    return report


def need_retrain(report_dict: Dict[str, Any], auc_threshold: float = 0.80) -> bool:
    """
    根据 Evidently 的 result.dict() 结果判断是否需要重训。
    当前策略：
    - 当前 AUC < auc_threshold 触发
    - 或 DataDriftPreset 报告 dataset_drift = True 触发
    """
    need = False

    try:
        metrics = report_dict.get("metrics", [])

        # 假设第一个 metric 是 ClassificationPreset
        if len(metrics) >= 1:
            class_result = metrics[0].get("result", {})
            current = class_result.get("current", {})

            auc = current.get("roc_auc")
            acc = current.get("accuracy")

            if auc is not None:
                print(f"[MONITOR] Current AUC = {auc:.3f}")
                if auc < auc_threshold:
                    print(
                        f"[MONITOR] AUC below threshold {auc_threshold:.2f}, mark for retrain."
                    )
                    need = True

            if acc is not None:
                print(f"[MONITOR] Current Accuracy = {acc:.3f}")

        # 假设第二个 metric 是 DataDriftPreset
        if len(metrics) >= 2:
            drift_result = metrics[1].get("result", {})
            dataset_drift = drift_result.get("dataset_drift")
            if dataset_drift is not None:
                print(f"[MONITOR] Dataset drift flag = {dataset_drift}")
                if bool(dataset_drift):
                    print("[MONITOR] Dataset drift detected, mark for retrain.")
                    need = True

    except Exception as e:
        print(f"[WARN] Failed to parse Evidently metrics for retrain decision: {e}")

    return need


def write_trigger_flag() -> None:
    """
    写一个简单的 flag 文件，用于提示/触发后续重训流程。
    在课程项目里，你可以选择：
    - 只写 flag，然后手动运行 python src/train.py
    - 或者在其它脚本里检测到这个 flag 后自动调用训练脚本。
    """
    TRIGGER_FLAG.parent.mkdir(parents=True, exist_ok=True)
    with TRIGGER_FLAG.open("w", encoding="utf-8") as f:
        f.write("1")
    print(f"[MONITOR] Retrain flag written to: {TRIGGER_FLAG}")


def main() -> None:
    # 加载 reference / current
    reference = load_reference()
    current = load_current()

    # 统一特征类型
    reference, current, num_cols, cat_cols = cast_feature_dtypes(reference, current)

    print("[INFO] Numerical features used:", num_cols)
    print("[INFO] Categorical features used:", cat_cols)
    print(f"[INFO] Reference shape: {reference.shape}")
    print(f"[INFO] Current shape:   {current.shape}")

    # DataDefinition + Dataset
    data_def = build_data_definition(num_cols, cat_cols)

    ref_ds = Dataset.from_pandas(reference, data_definition=data_def)
    cur_ds = Dataset.from_pandas(current, data_definition=data_def)

    # 构建 Report 并运行
    report = build_report()
    result = report.run(reference_data=ref_ds, current_data=cur_ds)

    # 保存 HTML 报告
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(REPORT_FILE))

    print(f"[INFO] Evidently performance report saved to: {REPORT_FILE}")

    # 根据 Evidently 指标判断是否需要重训
    try:
        report_dict = result.dict()
        if need_retrain(report_dict):
            print("[MONITOR] Need retrain = True")
            write_trigger_flag()
            # 如果你想直接在这里自动重训，可以取消下面的注释：
            # import os
            # os.system("python -m src.train")
        else:
            print("[MONITOR] Need retrain = False")
    except Exception as e:
        print(f"[WARN] Failed to build retrain decision from report: {e}")


if __name__ == "__main__":
    main()
