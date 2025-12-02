import sys
import os
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

# 这一步是为了让测试脚本能找到你的 src 和 deploy 文件夹
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 导入要测试的模块
from src.preprocessing import add_derived_features
from deploy.fastapi_app import app

# === 1. Unit Test (单元测试) ===
# 测试目标：src/preprocessing.py 里的计算逻辑是否正确
def test_add_derived_features():
    # 1. 造一点假数据
    dummy_data = pd.DataFrame({
        "Administrative": [5],
        "Informational": [2],
        "ProductRelated": [10],
        "Administrative_Duration": [100.0],
        "Informational_Duration": [50.0],
        "ProductRelated_Duration": [200.0]
    })

    # 2. 运行他的函数
    result_df = add_derived_features(dummy_data)

    # 3. 检查结果对不对 (Assert)
    # TotalPages 应该是 5 + 2 + 10 = 17
    assert result_df["TotalPages"].iloc[0] == 17
    # TotalDuration 应该是 100 + 50 + 200 = 350
    assert result_df["TotalDuration"].iloc[0] == 350.0

    print("✅ Unit Test Passed: Preprocessing works!")

# === 2. Integration Test (集成测试) ===
# 测试目标：你的 FastAPI 接口是否通畅
client = TestClient(app)

def test_api_prediction():
    # 1. 准备一个由 Case B 改编的测试 JSON
    payload = {
        "Administrative": 5,
        "Administrative_Duration": 205.5,
        "Informational": 2,
        "Informational_Duration": 60.0,
        "ProductRelated": 25,
        "ProductRelated_Duration": 850.0,
        "BounceRates": 0.01,
        "ExitRates": 0.02,
        "PageValues": 15.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": "2",  # 确保是字符串，符合你的部署逻辑
        "Browser": "2",
        "Region": "1",
        "TrafficType": "2",
        "VisitorType": "Returning_Visitor",
        "Weekend": True
    }

    # 2. 发送 POST 请求给你的 API
    response = client.post("/predict", json=payload)

    # 3. 检查 API 是不是返回了 200 OK
    assert response.status_code == 200

    # 4. 检查返回的数据里有没有 label 和 probability
    data = response.json()
    assert "label" in data
    assert "probability" in data
    assert 0 <= data["probability"] <= 1

    print("✅ Integration Test Passed: API works!")

# 如果直接运行这个文件，就跑一遍
if __name__ == "__main__":
    try:
        test_add_derived_features()
        test_api_prediction()
        print("\n🎉 All Tests Passed! System is healthy.")
    except AssertionError as e:
        print(f"\n❌ Test Failed: {e}")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
