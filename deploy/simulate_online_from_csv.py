from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from deploy.utils import predict_and_log

# ====== Path configuration (automatically resolve root directory based on current file) ======# noqa: E501
THIS_DIR = Path(__file__).resolve().parent  # deploy/
BASE_DIR = THIS_DIR.parent  # Project root directory DTI6302proj/

CSV_PATH = BASE_DIR / "monitoring" / "baseline" / "test_for_online_simulation.csv"
OUTPUT_REST_40 = BASE_DIR / "monitoring" / "baseline" / "test_remaining_40.csv"

LABEL_COL = "y_true"
DROP_COLS = ["TotalPages", "TotalDuration", "DurationPerPage"]
RANDOM_STATE = 42
# ===================================================


def main():
    # 1. Read CSV file
    df = pd.read_csv(CSV_PATH)

    # 2. Drop unnecessary columns
    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # 3. Split 60% (for simulating online predictions) + 40% (save separately)
    df_60, df_40 = train_test_split(
        df,
        test_size=0.40,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    # Optional: maintain consistent column order
    df_40 = df_40[df.columns]

    # 4. Save remaining 40% data
    df_40.to_csv(OUTPUT_REST_40, index=False)
    print(f"Saved remaining 40% data to: {OUTPUT_REST_40}")
    print(
    f"Number of rows for prediction (60%): {len(df_60)}, "
    f"Remaining data rows: {len(df_40)}"
)  # noqa: E501
    # 5. Loop through 60% data for online inference + logging # noqa: E501
    for idx, row in df_60.iterrows():
        row_dict = row.to_dict()

        y_true = row_dict.pop(LABEL_COL, None)

        record = predict_and_log(row_dict, y_true=y_true)

        print(f"[{idx}] prob={record['probability']:.4f}, label={record['label']}")


if __name__ == "__main__":
    main()
