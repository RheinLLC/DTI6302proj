import sys
import os
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# === 1. 环境设置 ===
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)

# 导入模块
from src.preprocessing import add_derived_features
from deploy.fastapi_app import app

# === 2. Unit Test (不变) ===
def test_add_derived_features():
    dummy_data = pd.DataFrame({
        "Administrative": [5],
        "Informational": [2],
        "ProductRelated": [10],
        "Administrative_Duration": [100.0],
        "Informational_Duration": [50.0],
        "ProductRelated_Duration": [200.0]
    })
    result_df = add_derived_features(dummy_data)
    assert result_df["TotalPages"].iloc[0] == 17
    assert result_df["TotalDuration"].iloc[0] == 350.0
    print("✅ Unit Test Passed")

# === 3. Integration Test (核武器版：Mocking) ===
# 这里的 patch 会拦截 deploy.utils.load_model 这个函数
@patch('deploy.utils.load_model')
def test_api_prediction(mock_load_model):
    # --- 🤖 造一个假模型 ---
    # 我们告诉系统：别去加载真文件了，用这个假模型代替
    fake_model = MagicMock()
    # 设定假模型每次预测都返回 [[0.8]] (80% 概率)
    fake_model.predict.return_value = np.array([[0.8]], dtype=np.float32)

    # 让 load_model 返回这个假模型
    mock_load_model.return_value = fake_model
    # ---------------------

    client = TestClient(app)

    # 准备数据 (Input)
    payload = {
        "Administrative": 5, "Administrative_Duration": 200.0,
        "Informational": 2, "Informational_Duration": 60.0,
        "ProductRelated": 25, "ProductRelated_Duration": 800.0,
        "BounceRates": 0.01, "ExitRates": 0.02, "PageValues": 15.0,
        "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": "2",
        "Browser": "2", "Region": "1", "TrafficType": "2",
        "VisitorType": "Returning_Visitor", "Weekend": True
    }

    # 发送请求
    response = client.post("/predict", json=payload)

    # --- 验证结果 ---
    # 只要 API 代码逻辑没问题，这里一定返回 200
    assert response.status_code == 200

    # 验证返回格式
    data = response.json()
    assert "label" in data
    assert "probability" in data
    # 验证是不是返回了我们设定的 0.8
    assert data["probability"] == 0.8

    print("✅ Integration Test Passed (with Mock Model)")

if __name__ == "__main__":
    # 本地运行也可以跑
    try:
        test_add_derived_features()
        # 本地跑的时候需要手动调用带 mock 的函数比较麻烦，
        # 所以本地只跑 unit test 验证基本逻辑，CI 上会自动跑全部。
        print("🚀 Local test check finished. Push to GitHub to run CI.")
    except Exception as e:
        print(f"Error: {e}")
