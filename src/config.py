from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "digit_cnn.keras"
REPORT_DIR = ARTIFACT_DIR / "reports"

IMAGE_SIZE = 28
NUM_CLASSES = 10
BATCH_SIZE = 128
EPOCHS = 15
VALIDATION_SPLIT = 0.1
SEED = 42
