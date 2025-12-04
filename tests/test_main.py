import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# === Environment Setup ===
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# Import your modules
# noqa: E402 tells flake8: this import not at file start is intentional, don't report!
from src.preprocessing import add_derived_features  # noqa: E402


# === 1. Unit Test (test preprocessing logic) ===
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


# === 2. Integration Test (test deployment API - Mock version) ===
@patch("deploy.utils.load_model")
def test_api_deployment_logic(mock_load_model):
    # 1. Create a "fake model"
    fake_model = MagicMock()
    # Tell the fake model: no matter who calls predict, always return [[0.88]]
    fake_model.predict.return_value = np.array([[0.88]], dtype=np.float32)

    # 2. Install the fake model
    mock_load_model.return_value = fake_model

    # 3. Now import app (placed here to ensure mock takes effect)
    from deploy.fastapi_app import app  # noqa: E402

    client = TestClient(app)

    # 4. Prepare real request data (Case B)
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

    # 5. Send request
    response = client.post("/predict", json=payload)

    # 6. Verify results
    assert response.status_code == 200, f"API Failed with {response.text}"

    data = response.json()
    assert "label" in data
    assert "probability" in data

    # Allow for floating point error tolerance
    assert data["probability"] == pytest.approx(0.88, abs=1e-4)

    print("✅ Integration Test Passed: Deployment API logic is working!")


if __name__ == "__main__":
    try:
        test_add_derived_features()
        print("Run 'pytest' to execute the integration test with mocks.")
    except Exception as e:
        print(e)
