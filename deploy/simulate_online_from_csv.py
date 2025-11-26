from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from deploy.utils import predict_and_log

# ====== 路径配置（基于当前文件自动推根目录） ======
THIS_DIR = Path(__file__).resolve().parent          # deploy/
BASE_DIR = THIS_DIR.parent                          # 项目根目录 DTI6302proj/

CSV_PATH = BASE_DIR / "monitoring" / "baseline" / "test_for_online_simulation.csv"
OUTPUT_REST_40 = BASE_DIR / "monitoring" / "baseline" / "test_remaining_40.csv"

LABEL_COL = "y_true"
DROP_COLS = ["TotalPages", "TotalDuration", "DurationPerPage"]
RANDOM_STATE = 42
# ===================================================

def main():
    # 1. 读取 CSV
    df = pd.read_csv(CSV_PATH)

    # 2. 删除不需要的列
    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # 3. 分割 60%（用于模拟在线预测） + 40%（单独保存）
    df_60, df_40 = train_test_split(
        df,
        test_size=0.40,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    # 可选：保持列顺序一致
    df_40 = df_40[df.columns]

    # 4. 保存 40% 数据
    df_40.to_csv(OUTPUT_REST_40, index=False)
    print(f"已保存剩余 40% 数据到: {OUTPUT_REST_40}")
    print(f"用于预测的 60% 行数: {len(df_60)}, 剩余数据行数: {len(df_40)}")

    # 5. 循环对 60% 数据进行在线推理 + logging
    for idx, row in df_60.iterrows():
        row_dict = row.to_dict()

        y_true = row_dict.pop(LABEL_COL, None)

        record = predict_and_log(row_dict, y_true=y_true)

        print(f"[{idx}] prob={record['probability']:.4f}, label={record['label']}")

if __name__ == "__main__":
    main()
