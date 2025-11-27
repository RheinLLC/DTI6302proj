.PHONY: init \
        offline_preprocess offline_train offline_pipeline \
        online_serve \
        monitor_run monitor_retrain monitor_cycle \
        demo_all

# ================================
# 0. Environment Initialization
# ================================
init:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

# ================================
# 1. Offline Training Sub-Pipeline
# ================================
# 1.1 Preprocess training data
offline_preprocess:
	python -m src.preprocessing

# 1.2 Model training
offline_train:
	python -m src.train

# 1.3 One-click offline pipeline: preprocessing -> training
offline_pipeline: offline_preprocess offline_train
	@echo "Offline training pipeline finished."

# ================================
# 2. Online Inference Sub-Pipeline
# ================================
# 2.1 Start the FastAPI online service
online_serve:
	uvicorn deploy.fastapi_app:app --reload

# ================================
# 3️. Monitoring & Retraining Sub-Pipeline
# ================================
# 3.1 Run Evidently monitoring
monitor_run:
	python -m monitoring.performance_monitor

# 3.2 Perform retraining based on the flag
monitor_retrain:
	python -m monitoring.check_and_retrain

# 3.3 A full monitoring cycle (monitor + retrain if needed)
monitor_cycle: monitor_run monitor_retrain
	@echo "Monitoring cycle (monitor + retrain if needed) finished."

# ================================
# 4. Demo Full Pipeline
# ================================
# Demo: Run offline training once, then perform a monitoring cycle.
# After this, run `make online_serve` in another terminal to start the API.
demo_all: offline_pipeline monitor_cycle
	@echo "Demo pipeline (train + monitor/retrain) ready. Now run 'make online_serve' in another terminal to start API."
