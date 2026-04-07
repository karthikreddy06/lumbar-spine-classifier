"""
Utility functions for training and inference.
"""

import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Get available device (CUDA or CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("✓ Using CPU")
    return device


def calculate_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Calculate classification accuracy."""
    predictions = logits.argmax(dim=1)
    correct = (predictions == labels).sum().item()
    return correct / labels.size(0)


def calculate_f1(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Calculate macro F1-score."""
    from sklearn.metrics import f1_score
    
    predictions = logits.argmax(dim=1).cpu().numpy()
    labels = labels.cpu().numpy()
    
    return f1_score(labels, predictions, average='macro', zero_division=0)
