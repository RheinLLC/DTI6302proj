# monitoring/generate_baseline.py

from pathlib import Path

import pandas as pd

from deploy.utils import build_model_inputs, load_model
from src.preprocessing import prepare_data

BASE_DIR = Path(__file__).resolve().parent.parent
BASELINE_FILE = BASE_DIR / "monitoring" / "baseline" / "baseline.csv"
REMAINDER_FILE = BASE_DIR / "monitoring" / "baseline" / "test_for_online_simulation.csv"

# Split by proportion
BASELINE_FRAC = 0.5


def main():

    data = prepare_data()
    X_test = data["X_test_df"]
    y_test = data["y_test"]

    # Wrap y_test into a Series so its index aligns with X_test
    y_test_series = pd.Series(y_test, index=X_test.index)

    # ===== 1) Sample the baseline set by proportion =====
    baseline_X = X_test.sample(frac=BASELINE_FRAC, random_state=42).copy()
    baseline_y = y_test_series.loc[baseline_X.index]

    print(
        f"[INFO] Baseline samples: {len(baseline_X)} "
        f"({BASELINE_FRAC * 100:.0f}% of test set)"
    )

    # ===== 2) Use the remaining test samples for simulated online inference =====
    remainder_X = X_test.drop(index=baseline_X.index).copy()
    remainder_y = y_test_series.drop(index=baseline_X.index).copy()

    print(f"[INFO] Remainder samples: {len(remainder_X)} saved for online simulation")

    # Save the remainder dataset
    remainder_df = remainder_X.copy()
    remainder_df["y_true"] = remainder_y.values
    REMAINDER_FILE.parent.mkdir(parents=True, exist_ok=True)
    remainder_df.to_csv(REMAINDER_FILE, index=False)

    # ===== 3) Run model predictions on the baseline set (for reference) =====
    model = load_model()

    y_pred_proba = []
    y_pred_label = []

    for _, row in baseline_X.iterrows():
        raw = row.to_dict()
        inputs = build_model_inputs(raw)
        proba = float(model.predict(inputs, verbose=0)[0, 0])
        label = int(proba >= 0.5)

        y_pred_proba.append(proba)
        y_pred_label.append(label)

    baseline_df = baseline_X.copy()
    baseline_df["y_true"] = baseline_y.values
    baseline_df["y_pred_proba"] = y_pred_proba
    baseline_df["y_pred_label"] = y_pred_label

    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    baseline_df.to_csv(BASELINE_FILE, index=False)

    print(f"[INFO] Baseline saved to: {BASELINE_FILE}")
    print(f"[INFO] Remainder test data saved to: {REMAINDER_FILE}")


if __name__ == "__main__":
    main()
