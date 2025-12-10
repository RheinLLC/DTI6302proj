# DTI6302proj

End-to-end pipeline for the UCI Online Shoppers Intention dataset: TensorFlow tabular model with numerical normalization and categorical embeddings, FastAPI inference, Evidently-based monitoring, and automated retraining hooks.

## Requirements
- Python 3.11; virtual environments recommended.
- Install dependencies: `pip install -r requirements.txt` (or `make init`).
- Data: place `data/online_shoppers_intention.csv` in `data/` (already included for convenience).

## Repository layout
- `src/preprocessing.py`: schema enforcement, derived features, train/val/test split, TensorFlow input dict builder.
- `src/model.py`: Keras tabular model with normalization + embeddings + MLP head.
- `src/train.py`: trains the model, logs to `logs/fit/...`, and saves to `models/saved_model/online_shoppers_emb.keras`.
- `deploy/fastapi_app.py` + `deploy/utils.py`: FastAPI service and shared prediction/logging helpers.
- `deploy/simulate_online_from_csv.py`: replay test samples to simulate online traffic and log predictions.
- `monitoring/generate_baseline.py`: build baseline and remainder datasets from the held-out test split.
- `monitoring/performance_monitor.py`: Evidently performance+drift report to `monitoring/reports/performance_report.html`; writes `monitoring/trigger/need_retrain.flag` when metrics degrade.
- `monitoring/check_and_retrain.py`: retrain via `src.train` if the flag exists.
- `tests/test_main.py`: unit test for derived features and mocked API integration test.
- `notebooks/`: exploratory notebooks for training and deployment.

## Training (offline)
1) Ensure the dataset is in `data/online_shoppers_intention.csv`.
2) Train and export the model: `python -m src.train` (or `make offline_train`). The SavedModel is stored at `models/saved_model/online_shoppers_emb.keras`.
3) Optional: build baseline and simulated-online sets after training: `python -m monitoring.generate_baseline`.

## Serving (online inference)
- Start the API locally: `uvicorn deploy.fastapi_app:app --reload`.
- Example request:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "Weekend": true,
    "y_true": 1
  }'
```
- Response includes `label`, `probability`, `threshold`, `request_id`, and timestamps. Providing `y_true` logs ground truth for monitoring.
- Predictions and metadata are appended to `monitoring/logs/online_shoppers_predictions.jsonl`.
- Environment knobs: `MODEL_VERSION` (metadata) and `PREDICTION_THRESHOLD` (decision threshold).

## Docker
- Build the image from the repo root: `docker build -t dti6302proj .`.
- Run the container (FastAPI exposed on `8080`): `docker run --rm -p 8080:8080 dti6302proj`.
- Override envs if needed: `docker run --rm -p 8080:8080 -e MODEL_VERSION=docker -e PREDICTION_THRESHOLD=0.5 dti6302proj`.
- To persist logs/reports outside the container, mount the monitoring folder: `docker run --rm -p 8080:8080 -v $PWD/monitoring:/app/monitoring dti6302proj`.

## Monitoring & retraining loop
- Generate Evidently report + drift/performance decision: `python -m monitoring.performance_monitor`.
  - Outputs HTML to `monitoring/reports/performance_report.html` and writes `monitoring/trigger/need_retrain.flag` when AUC drops or drift is detected.
- Act on the flag: `python -m monitoring.check_and_retrain` (or `make monitor_cycle`) retrains via `src.train` and clears the flag.
- Simulate online traffic for logging: `python -m deploy.simulate_online_from_csv` replays 60% of the remainder set and logs each prediction.

## Testing & CI
- Run tests: `pytest`.
- Linting (same as CI): `isort --check-only .`, `black .`, `flake8 .`.
- GitHub Actions workflow `.github/workflows/ci_light.yml` runs import sanity checks, linting, and tests on pushes/PRs.

## Notes
- Model inputs must match the preprocessing pipeline: numerical stats plus derived features (`TotalPages`, `TotalDuration`, `DurationPerPage`) and categorical lookups. For custom clients, mirror `deploy.utils.build_model_inputs`.
- Logs and reports accumulate under `monitoring/`; archive or clean them between runs if desired.
