.PHONY: init \
        offline_preprocess offline_train offline_pipeline \
        online_serve \
        monitor_run monitor_retrain monitor_cycle \
        demo_all

# ================================
# 0. 环境初始化（通用）
# ================================
init:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

# ================================
# 1. 离线训练子流程（Offline Training）
# ================================
# 1.1 预处理训练数据
offline_preprocess:
	python -m src.preprocessing

# 1.2 训练模型（内部会 import src.model）
offline_train:
	python -m src.train

# 1.3 一键离线流水线：预处理 -> 训练
offline_pipeline: offline_preprocess offline_train
	@echo "Offline training pipeline finished."

# ================================
# 2. 在线推理子流程（Online Inference）
# ================================
# 2.1 启动 FastAPI 在线服务（只负责加载已有模型并预测）
online_serve:
	uvicorn deploy.fastapi_app:app --host 0.0.0.0 --port 8000 --reload

# ================================
# 3️. 监控 & 重训子流程（Monitoring & Retrain）
# ================================
# 3.1 跑 Evidently 监控：生成报告 & 决定是否需要重训（写 flag）
monitor_run:
	python -m monitoring.performance_monitor

# 3.2 根据 flag 决定是否重新训练（内部再调用 train）
monitor_retrain:
	python -m monitoring.check_and_retrain

# 3.3 监控 + 条件重训 的一个完整 cycle
monitor_cycle: monitor_run monitor_retrain
	@echo "Monitoring cycle (monitor + retrain if needed) finished."

# ================================
# 4. Demo 一键链路（可选，用来课堂演示）
# ================================
# Demo：先离线训一次，再启动服务，同时演示监控周期
demo_all: offline_pipeline monitor_cycle
	@echo "Demo pipeline (train + monitor/retrain) ready. Now run 'make online_serve' in another terminal to start API."
