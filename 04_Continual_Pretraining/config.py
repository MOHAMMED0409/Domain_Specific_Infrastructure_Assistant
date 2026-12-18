from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "Qwen/Qwen2.5-1.5B"

DATA_DIR = BASE_DIR / "04_Continual_Pretraining" / "data"
TRAIN_FILE = DATA_DIR / "train.npy"
VALIDATION_FILE = DATA_DIR / "validation.npy"

OUTPUT_DIR = BASE_DIR / "04_Continual_Pretraining" / "checkpoints"

# Training settings
SEQUENCE_LENGTH = 512
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

# Smoke test: only a few batches initially
MAX_TRAIN_STEPS = 5
MAX_VALIDATION_STEPS = 2

SAVE_EVERY_STEPS = 5

# Device
DEVICE = "mps"