# monitoring/check_and_retrain.py
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TRIGGER_FLAG = BASE_DIR / "monitoring" / "trigger" / "need_retrain.flag"
TRAIN_SCRIPT = BASE_DIR / "src" / "train.py"


def main():
    print(f"[INFO] Checking retrain trigger at: {TRIGGER_FLAG}")

    if not TRIGGER_FLAG.exists():
        print("[INFO] No retrain required. Exiting.")
        return

    print("[ALERT] Retrain flag detected! Starting retraining...")

    # Call the training script
    try:
        subprocess.run([sys.executable, str(TRAIN_SCRIPT)], check=True)
        print("[INFO] Retraining completed successfully.")
    except subprocess.CalledProcessError as e:
        print("[ERROR] Retrain script failed:", e)
        return

    # Remove the flag file
    try:
        TRIGGER_FLAG.unlink()
        print(f"[INFO] Retrain flag removed: {TRIGGER_FLAG}")
    except Exception as e:
        print("[WARN] Failed to remove trigger flag:", e)


if __name__ == "__main__":
    main()
