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
from src.preprocessing import add_derived_features

# 注意：在导入 app 之前，我们稍后会 mock 掉模型加载的部分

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


# === 2. Integration Test (测试部署 API) ===
# 关键点：这里用了 @patch，它会拦截 'deploy.utils.load_model' 这个函数
# 意思是：当 API 试图加载模型时，不要真的去读文件，而是用我给你的这个“假替身”
@patch("deploy.utils.load_model")
def test_api_deployment_logic(mock_load_model):
    # 1. 制造一个“假模型”
    fake_model = MagicMock()
    # 告诉假模型：不管谁调用你预测，你都返回 [[0.88]]
    fake_model.predict.return_value = np.array([[0.88]], dtype=np.float32)

    # 2. 把假模型安装上去
    mock_load_model.return_value = fake_model

    # 3. 现在才导入 app，确保它用到的是假模型
    from deploy.fastapi_app import app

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

    # 5. 发送请求 (真的在测你的 API 代码！)
    response = client.post("/predict", json=payload)

    # 6. 验证 Deployment 逻辑是否正确
    # 如果你的 API 代码写的对，状态码必须是 200
    assert response.status_code == 200, f"API Failed with {response.text}"

    # 验证返回格式是否符合预期
    data = response.json()
    assert "label" in data
    assert "probability" in data
    assert data["probability"] == pytest.approx(0.88, abs=1e-4)  # 验证结果是否透传

    print("✅ Integration Test Passed: Deployment API logic is working!")


if __name__ == "__main__":
    # 本地跑的时候，如果不装 pytest，手动跑这个
    try:
        test_add_derived_features()
        print("Run 'pytest' to execute the integration test with mocks.")
    except Exception as e:
        print(e)
