# monitoring/performance_monitor.py

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset

# Path configuration
BASE_DIR = Path(__file__).resolve().parent.parent
BASELINE_FILE = BASE_DIR / "monitoring" / "baseline" / "baseline.csv"
LOG_FILE = BASE_DIR / "monitoring" / "logs" / "online_shoppers_predictions.jsonl"
REPORT_FILE = BASE_DIR / "monitoring" / "reports" / "performance_report.html"
TRIGGER_FLAG = BASE_DIR / "monitoring" / "trigger" / "need_retrain.flag"

# Feature column definitions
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


# 1. Load baseline (reference)
def load_reference() -> pd.DataFrame:
    if not BASELINE_FILE.exists():
        raise FileNotFoundError(f"Baseline file not found: {BASELINE_FILE}")
    df = pd.read_csv(BASELINE_FILE)
    return df


# 2. Load current data from the jsonl prediction logs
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

            # Align field names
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

    # Keep only records that contain y_true
    if "y_true" in df.columns:
        df = df[~pd.isna(df["y_true"])]

    if df.empty:
        raise RuntimeError(
            "[ERROR] Current logs contain no y_true. "
            "Please provide ground truth labels in /predict."
        )

    return df


# 3. Normalize feature dtypes
def cast_feature_dtypes(reference: pd.DataFrame, current: pd.DataFrame):
    # Apply dtype conversions only to features that exist in both datasets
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


# 4. Build DataDefinition
def build_data_definition(num_cols, cat_cols):
    definition = DataDefinition(
        classification=[
            BinaryClassification(
                target="y_true",
                prediction="y_pred_label",
                prediction_probas="y_pred_proba",
                pos_label=1,  # Revenue=1 as the positive class
            )
        ],
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
    )
    return definition


# 5. Build Evidently Report (performance + drift)
def build_report() -> Report:
    report = Report(
        metrics=[
            ClassificationPreset(),  # Performance metrics
            DataDriftPreset(),  # Feature distribution drift
        ]
    )
    return report


def need_retrain(report_dict: Dict[str, Any], auc_threshold: float = 0.80) -> bool:
    """
    Determine whether retraining is needed based on Evidently's result.dict().
    Current strategy:
    - Trigger when current AUC < auc_threshold
    - Or when DataDriftPreset reports dataset_drift = True
    """
    need = False

    try:
        metrics = report_dict.get("metrics", [])

        # Assume the first metric is ClassificationPreset
        if len(metrics) >= 1:
            class_result = metrics[0].get("result", {})
            current = class_result.get("current", {})

            auc = current.get("roc_auc")
            acc = current.get("accuracy")

            if auc is not None:
                print(f"[MONITOR] Current AUC = {auc:.3f}")
                if auc < auc_threshold:
                    print(
                        f"[MONITOR] AUC below threshold {auc_threshold:.2f},"
                        "mark for retrain."
                    )
                    need = True

            if acc is not None:
                print(f"[MONITOR] Current Accuracy = {acc:.3f}")

        # Assume the second metric is DataDriftPreset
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
    A flag file to trigger the retraining process.
    """
    TRIGGER_FLAG.parent.mkdir(parents=True, exist_ok=True)
    with TRIGGER_FLAG.open("w", encoding="utf-8") as f:
        f.write("1")
    print(f"[MONITOR] Retrain flag written to: {TRIGGER_FLAG}")


def main() -> None:
    # Load reference and current datasets
    reference = load_reference()
    current = load_current()

    # Normalize feature dtypes
    reference, current, num_cols, cat_cols = cast_feature_dtypes(reference, current)

    print("[INFO] Numerical features used:", num_cols)
    print("[INFO] Categorical features used:", cat_cols)
    print(f"[INFO] Reference shape: {reference.shape}")
    print(f"[INFO] Current shape:   {current.shape}")

    # DataDefinition + Dataset
    data_def = build_data_definition(num_cols, cat_cols)

    ref_ds = Dataset.from_pandas(reference, data_definition=data_def)
    cur_ds = Dataset.from_pandas(current, data_definition=data_def)

    # Build the report and execute it
    report = build_report()
    result = report.run(reference_data=ref_ds, current_data=cur_ds)

    # Save the HTML report
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(REPORT_FILE))

    print(f"[INFO] Evidently performance report saved to: {REPORT_FILE}")

    # Decide whether retraining is needed based on Evidently metrics
    try:
        report_dict = result.dict()
        if need_retrain(report_dict):
            print("[MONITOR] Need retrain = True")
            write_trigger_flag()
        else:
            print("[MONITOR] Need retrain = False")
    except Exception as e:
        print(f"[WARN] Failed to build retrain decision from report: {e}")


if __name__ == "__main__":
    main()
