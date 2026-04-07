"""
Configuration settings for the lumbar spine classification project.
"""

from pathlib import Path
from typing import Dict, List

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
LOGS_DIR = OUTPUT_DIR / "logs"

# Create directories if they don't exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset configuration
IMAGE_SIZE: int = 224
BATCH_SIZE: int = 32
NUM_WORKERS: int = 4
PIN_MEMORY: bool = True

# Training configuration
EPOCHS: int = 50
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 1e-4
PATIENCE: int = 10  # Early stopping patience

# Model configuration
MODEL_NAME: str = "efficientnet_b3"
PRETRAINED: bool = True
NUM_CLASSES_PER_CONDITION: int = 3  # Normal/Mild, Moderate, Severe

# Multi-label classification targets
SPINE_CONDITIONS: List[str] = [
    "Left Neural Foraminal Narrowing",
    "Right Neural Foraminal Narrowing",
    "Left Subarticular Stenosis",
    "Right Subarticular Stenosis",
    "Spinal Canal Stenosis"
]

NUM_CONDITIONS: int = len(SPINE_CONDITIONS)

# Severity levels
SEVERITY_LEVELS: List[str] = ["Normal/Mild", "Moderate", "Severe"]

# Optimization configuration
OPTIMIZER: str = "adamw"
SCHEDULER: str = "cosine"  # Options: "cosine", "step", "exponential"
USE_MIXED_PRECISION: bool = True

# Data augmentation configuration
AUGMENTATION_CONFIG: Dict = {
    "horizontal_flip_p": 0.5,
    "vertical_flip_p": 0.3,
    "rotation_limit": 15,
    "brightness_contrast_p": 0.3,
    "elastic_transform_p": 0.2,
    "grid_distort_p": 0.2,
}

# Class weights for imbalanced data
USE_CLASS_WEIGHTS: bool = True

# Device configuration
DEVICE: str = "cuda"  # "cuda" or "cpu"

# Logging configuration
LOG_INTERVAL: int = 10  # Log metrics every N batches
SAVE_CHECKPOINT_INTERVAL: int = 5  # Save checkpoint every N epochs

# Seed for reproducibility
RANDOM_SEED: int = 42

# Validation split
VAL_SPLIT: float = 0.2
TEST_SPLIT: float = 0.1

# Grad-CAM layer to visualize
GRADCAM_LAYER: str = "blocks.6"  # For EfficientNet

# Model checkpoint path
BEST_MODEL_PATH: str = str(MODELS_DIR / "best_model.pt")
LAST_MODEL_PATH: str = str(MODELS_DIR / "last_model.pt")
SCALER_PATH: str = str(MODELS_DIR / "scaler.pt")
CLASS_WEIGHTS_PATH: str = str(MODELS_DIR / "class_weights.pt")
