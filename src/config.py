"""
Configuration settings for lumbar spine classification.
All constants defined here for easy modification.
"""

from pathlib import Path
from typing import List

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Create directories
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# DATASET & MODEL
# ============================================================================
# Classification task:
# 5 spine conditions × 3 severity levels = 15 classes

SPINE_CONDITIONS: List[str] = [
    "Left Neural Foraminal Narrowing",
    "Right Neural Foraminal Narrowing", 
    "Left Subarticular Stenosis",
    "Right Subarticular Stenosis",
    "Spinal Canal Stenosis"
]

SEVERITY_LEVELS: List[str] = [
    "Normal/Mild",
    "Moderate",
    "Severe"
]

NUM_CONDITIONS = len(SPINE_CONDITIONS)  # 5
NUM_SEVERITY_LEVELS = len(SEVERITY_LEVELS)  # 3
NUM_CLASSES = NUM_CONDITIONS * NUM_SEVERITY_LEVELS  # 15

# ============================================================================
# TRAINING PARAMETERS
# ============================================================================
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 50
PATIENCE = 10  # Early stopping

# ============================================================================
# MODEL PARAMETERS
# ============================================================================
IMAGE_SIZE = 224
MODEL_NAME = "efficientnet_b3"
PRETRAINED = True
DROPOUT_RATE = 0.3

# ============================================================================
# DATA PARAMETERS
# ============================================================================
VAL_SPLIT = 0.2  # 20% validation
TEST_SPLIT = 0.1  # 10% test
TRAIN_SPLIT = 1.0 - VAL_SPLIT - TEST_SPLIT  # 70% train

NUM_WORKERS = 4
PIN_MEMORY = True

# ============================================================================
# AUGMENTATION
# ============================================================================
USE_AUGMENTATION = True

# ============================================================================
# OPTIMIZATION
# ============================================================================
USE_MIXED_PRECISION = True

# ============================================================================
# DEVICE
# ============================================================================
DEVICE = "cuda"  # "cuda" or "cpu", automatically detected

# ============================================================================
# RANDOM SEED
# ============================================================================
RANDOM_SEED = 42

# ============================================================================
# MODEL PATHS
# ============================================================================
BEST_MODEL_PATH = OUTPUT_DIR / "best_model.pth"
LAST_MODEL_PATH = OUTPUT_DIR / "last_model.pth"
