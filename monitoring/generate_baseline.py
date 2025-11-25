# monitoring/generate_baseline.py

import sys
from pathlib import Path
import pandas as pd

# ---------------------------
# 修复 Python 路径问题
# ---------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.preprocessing import prepare_data
from deploy.utils import load_model, build_model_inputs


BASE_DIR = Path(__file__).resolve().parent.parent
BASELINE_FILE = BASE_DIR / "monitoring" / "baseline" / "baseline.csv"

# 按比例划分，例如 0.5
BASELINE_FRAC = 0.5


def main():

    data = prepare_data()
    X_test = data["X_test_df"]
    y_test = data["y_test"]

    # 把 y_test 包成 Series，并用 X_test 的索引对齐
    y_test_series = pd.Series(y_test, index=X_test.index)

    # 按比例从 X_test 抽样（索引仍然是原始索引）
    baseline_X = X_test.sample(frac=BASELINE_FRAC, random_state=42).copy()
    # 用同样的索引在 y_test_series 里取标签
    baseline_y = y_test_series.loc[baseline_X.index]

    print(
        f"[INFO] Selected {len(baseline_X)} samples as baseline "
        f"({BASELINE_FRAC * 100:.0f}% of test set)"
    )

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


if __name__ == "__main__":
    main()
