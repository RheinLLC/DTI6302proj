import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# === 环境设置 ===
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# 导入你的模块
# noqa: E402 告诉 flake8：这行导入不在文件开头是故意的，别报错！
from src.preprocessing import add_derived_features  # noqa: E402


# === 1. Unit Test (测试预处理逻辑) ===
def test_add_derived_features():
    dummy_data = pd.DataFrame(
        {
            "Administrative": [5],
            "Informational": [2],
            "ProductRelated": [10],
            "Administrative_Duration": [100.0],
            "Informational_Duration": [50.0],
            "ProductRelated_Duration": [200.0],
        }
    )
    result_df = add_derived_features(dummy_data)
    assert result_df["TotalPages"].iloc[0] == 17
    print("✅ Unit Test Passed")


# === 2. Integration Test (测试部署 API - Mock 版) ===
@patch("deploy.utils.load_model")
def test_api_deployment_logic(mock_load_model):
    # 1. 制造一个“假模型”
    fake_model = MagicMock()
    # 告诉假模型：不管谁调用你预测，你都返回 [[0.88]]
    fake_model.predict.return_value = np.array([[0.88]], dtype=np.float32)

    # 2. 把假模型安装上去
    mock_load_model.return_value = fake_model

    # 3. 现在才导入 app (放在这里是为了确保 mock 生效)
    from deploy.fastapi_app import app  # noqa: E402

    client = TestClient(app)

    # 4. 准备真实请求数据 (Case B)
    payload = {
        "Administrative": 5,
        "Administrative_Duration": 200.0,
        "Informational": 2,
        "Informational_Duration": 60.0,
        "ProductRelated": 25,
        "ProductRelated_Duration": 800.0,
        "BounceRates": 0.01,
        "ExitRates": 0.02,
        "PageValues": 15.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": "2",
        "Browser": "2",
        "Region": "1",
        "TrafficType": "2",
        "VisitorType": "Returning_Visitor",
        "Weekend": True,
    }

    # 5. 发送请求
    response = client.post("/predict", json=payload)

    # 6. 验证结果
    assert response.status_code == 200, f"API Failed with {response.text}"

    data = response.json()
    assert "label" in data
    assert "probability" in data

    # 允许浮点数误差
    assert data["probability"] == pytest.approx(0.88, abs=1e-4)

    print("✅ Integration Test Passed: Deployment API logic is working!")


if __name__ == "__main__":
    try:
        test_add_derived_features()
        print("Run 'pytest' to execute the integration test with mocks.")
    except Exception as e:
        print(e)
