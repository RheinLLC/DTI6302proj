# src/preprocessing.py
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Original CSV path is by default in data/ directory
DEFAULT_DATA_PATH = os.path.join("data", "online_shoppers_intention.csv")

# Columns with integer codes but categorical semantics
INT_CATEGORICAL_COLS = ["OperatingSystems", "Browser", "Region", "TrafficType"]

# Original features that are numerical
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
    """Read the raw CSV dataset into a pandas DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    return df


def enforce_schema_and_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce schema and types:
    - Convert INT_CATEGORICAL_COLS to string for categorical inputs
    - Ensure all categorical columns are cast to string for StringLookup processing
    """
    df = df.copy()

    # Convert integer-encoded categorical columns to string first
    for col in INT_CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype("string")

    # Safely convert boolean columns to string
    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype("string")

    # Treat all object-type columns uniformly as string
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("string")

    return df


def compute_derived_features(row):
    """
    Compute the same derived features as in add_derived_features for a single record.
    The row may be a dict or a pandas.Series.
    """
    admin = float(row["Administrative"])
    info = float(row["Informational"])
    prod = float(row["ProductRelated"])

    admin_dur = float(row["Administrative_Duration"])
    info_dur = float(row["Informational_Duration"])
    prod_dur = float(row["ProductRelated_Duration"])

    total_pages = admin + info + prod
    total_duration = admin_dur + info_dur + prod_dur
    duration_per_page = total_duration / (total_pages + 1e-3)

    return total_pages, total_duration, duration_per_page


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived feature columns to all rows in the DataFrame.
    """
    df = df.copy()

    df["TotalPages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]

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
    Unified handling of missing values and numeric anomalies:
    - Categorical columns: fill missing values with "NA"
    - Numerical columns: fill missing values with the median
    - Duration-type columns: apply 99th-percentile clipping to reduce extreme values
    """
    df = df.copy()

    # Categorical columns: fill missing values with a unified placeholder
    for col in cat_cols:
        df[col] = df[col].astype("string").fillna("NA")

    # Numerical columns: fill missing values with the median
    for col in num_cols:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    # Apply upper clipping to several Duration columns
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
    First split into train/test, then split val from the train portion.
    test_size: proportion of the entire dataset used for test
    val_size: desired proportion of the entire dataset used for validation
    """
    # First perform the overall train/test split
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Then split val from train_full
    val_size_rel = val_size / (1.0 - test_size)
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
    Convert a DataFrame into the input dict required by a multi-input Keras model:
    {
        "num_inputs": <float32 tensor of shape (N, len(num_cols))>,
        "<cat>_inp":  <string tensor of shape (N, 1)>,
        ...
    }
    """
    # Numerical features
    num_array = X_df[num_cols].to_numpy(dtype=np.float32)
    inputs = {
        "num_inputs": tf.convert_to_tensor(num_array, dtype=tf.float32),
    }

    # Categorical features
    for col in cat_cols:
        arr = X_df[col].astype("string").fillna("NA").to_numpy().reshape(-1, 1)
        inputs[f"{col}_inp"] = tf.convert_to_tensor(arr, dtype=tf.string)

    return inputs


def prepare_data(
    path: str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
):
    """
    Entry point of the entire automated data preprocessing pipeline
    """
    df = load_raw_dataset(path)

    # === 1) Extract the target column Revenue first ===
    if "Revenue" not in df.columns:
        raise KeyError("Expected 'Revenue' column as target")

    y_raw = df["Revenue"]

    # Support common formats: bool / string / 0-1 integers
    if y_raw.dtype == "bool":
        y_all = y_raw.astype(int).to_numpy()
    else:
        y_all = (
            y_raw.astype("string")
            .str.lower()
            .map(lambda v: 1 if v == "true" else 0)
            .to_numpy()
        )

    # Separate out the feature portion
    X_all = df.drop(columns=["Revenue"])

    # === 2) Apply schema and type normalization to the feature set ===
    X_all = enforce_schema_and_types(X_all)

    # Add derived features
    X_all = add_derived_features(X_all)

    # Initial separation of numerical and categorical columns
    cat_cols = X_all.select_dtypes(
        include=["object", "bool", "string"]
    ).columns.tolist()
    num_cols = X_all.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # Treat TotalPages / TotalDuration / DurationPerPage as numerical columns
    for extra_col in ["TotalPages", "TotalDuration", "DurationPerPage"]:
        if extra_col in X_all.columns and extra_col not in num_cols:
            num_cols.append(extra_col)

    # Handle missing values and outliers
    X_all = handle_missing_and_outliers(X_all, num_cols, cat_cols)

    # Split into train / val / test sets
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

    # Compute class weights to mitigate class imbalance
    classes = np.array([0, 1])
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {0: cw[0], 1: cw[1]}

    # Build the dict-of-tensors input structure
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
