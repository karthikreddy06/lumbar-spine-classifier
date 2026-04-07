"""
Utility functions for the lumbar spine classification project.
"""

import random
from typing import Tuple, Dict, List
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)
from pathlib import Path


def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Get the appropriate device (CPU or GPU).
    
    Returns:
        torch.device: CPU or CUDA device
    """
    if torch.cuda.is_available():
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    else:
        print("⚠ GPU not available, using CPU")
        return torch.device("cpu")


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    filepath: str
) -> None:
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch number
        metrics: Dictionary of metrics
        filepath: Path where to save checkpoint
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics
    }
    torch.save(checkpoint, filepath)
    print(f"✓ Checkpoint saved: {filepath}")


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    filepath: str = None
) -> Tuple[nn.Module, Optional[torch.optim.Optimizer], int, Dict]:
    """
    Load model checkpoint.
    
    Args:
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        filepath: Path to checkpoint file
        
    Returns:
        Tuple of (model, optimizer, epoch, metrics)
    """
    checkpoint = torch.load(filepath, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    epoch = checkpoint.get("epoch", 0)
    metrics = checkpoint.get("metrics", {})
    
    print(f"✓ Checkpoint loaded from: {filepath}")
    return model, optimizer, epoch, metrics


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Calculate comprehensive metrics for multi-label classification.
    
    Args:
        y_true: True labels (N, num_conditions)
        y_pred: Predicted labels (N, num_conditions)
        class_names: List of condition names
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Overall accuracy
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    
    # Macro and weighted F1
    metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    
    # Per-class metrics
    if class_names:
        for i, class_name in enumerate(class_names):
            class_pred = y_pred[:, i]
            class_true = y_true[:, i]
            
            metrics[f"f1_{class_name}"] = f1_score(
                class_true, class_pred, average="macro", zero_division=0
            )
            metrics[f"acc_{class_name}"] = accuracy_score(class_true, class_pred)
    
    return metrics


def plot_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    condition_names: List[str],
    save_path: Optional[str] = None
) -> None:
    """
    Plot confusion matrices for each condition.
    
    Args:
        y_true: True labels (N, num_conditions)
        y_pred: Predicted labels (N, num_conditions)
        condition_names: Names of conditions
        save_path: Path to save figure
    """
    num_conditions = y_true.shape[1]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i in range(num_conditions):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[i],
            cbar_kws={"label": "Count"}
        )
        axes[i].set_title(f"Confusion Matrix: {condition_names[i]}")
        axes[i].set_ylabel("True Label")
        axes[i].set_xlabel("Predicted Label")
    
    # Hide the extra subplot if we have 5 conditions
    if num_conditions < len(axes):
        axes[-1].axis("off")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Confusion matrices saved: {save_path}")
    
    plt.close()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None
) -> None:
    """
    Plot training and validation loss/metrics over epochs.
    
    Args:
        history: Dictionary with training history
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    # Loss
    if "train_loss" in history:
        axes[0].plot(history["train_loss"], label="Train Loss", marker="o")
    if "val_loss" in history:
        axes[0].plot(history["val_loss"], label="Val Loss", marker="s")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy or F1
    if "train_f1" in history and "val_f1" in history:
        axes[1].plot(history["train_f1"], label="Train F1", marker="o")
        axes[1].plot(history["val_f1"], label="Val F1", marker="s")
    elif "train_acc" in history and "val_acc" in history:
        axes[1].plot(history["train_acc"], label="Train Acc", marker="o")
        axes[1].plot(history["val_acc"], label="Val Acc", marker="s")
    
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metric")
    axes[1].set_title("Training and Validation Metrics")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Training history saved: {save_path}")
    
    plt.close()


def get_class_weights(
    labels: np.ndarray,
    num_classes: int
) -> torch.Tensor:
    """
    Calculate class weights to handle imbalanced data.
    
    Args:
        labels: Array of labels (N, num_conditions)
        num_classes: Number of classes per condition
        
    Returns:
        Tensor of class weights
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    class_weights = []
    
    for condition_idx in range(labels.shape[1]):
        labels_condition = labels[:, condition_idx]
        weights = compute_class_weight(
            "balanced",
            classes=np.arange(num_classes),
            y=labels_condition
        )
        class_weights.append(torch.tensor(weights, dtype=torch.float32))
    
    return torch.stack(class_weights)


def log_metrics(
    metrics: Dict[str, float],
    epoch: int,
    stage: str = "Val",
    print_interval: int = 1
) -> None:
    """
    Print formatted metrics.
    
    Args:
        metrics: Dictionary of metrics
        epoch: Current epoch
        stage: Stage name (Train/Val)
        print_interval: Print every N epochs
    """
    msg = f"[{stage}] Epoch {epoch} | "
    for key, value in metrics.items():
        if isinstance(value, float):
            msg += f"{key}: {value:.4f} | "
    print(msg)


def ensure_dir(directory: str) -> None:
    """
    Ensure a directory exists.
    
    Args:
        directory: Directory path
    """
    Path(directory).mkdir(parents=True, exist_ok=True)
