"""
Validation loop for lumbar spine classification.
"""

from typing import Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_conditions: int = 5,
    condition_names: list = None
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """
    Validate model on validation set.
    
    Args:
        model: Model to validate
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to use (CPU/GPU)
        num_conditions: Number of conditions
        condition_names: Names of conditions
        
    Returns:
        Tuple of (avg_loss, metrics_dict, predictions, true_labels)
    """
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating", leave=False)
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            logits = model(images)
            
            # Compute loss
            loss = sum(
                criterion[i](logits[i], labels[:, i])
                for i in range(num_conditions)
            ) / num_conditions
            
            total_loss += loss.item()
            
            # Get predictions
            batch_preds = model.get_predictions(logits)
            batch_labels = labels.cpu().numpy()
            
            all_preds.append(batch_preds)
            all_labels.append(batch_labels)
            
            pbar.update(1)
    
    # Concatenate all predictions
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # Calculate metrics
    from utils import calculate_metrics
    metrics = calculate_metrics(all_labels, all_preds, condition_names)
    
    avg_loss = total_loss / len(val_loader)
    
    return avg_loss, metrics, all_preds, all_labels


def validate_with_probabilities(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_conditions: int = 5,
    condition_names: list = None
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate model and return probabilities.
    
    Args:
        model: Model to validate
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to use
        num_conditions: Number of conditions
        condition_names: Names of conditions
        
    Returns:
        Tuple of (avg_loss, metrics, predictions, probabilities, true_labels)
    """
    model.eval()
    total_loss = 0
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating", leave=False)
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            logits = model(images)
            
            # Compute loss
            loss = sum(
                criterion[i](logits[i], labels[:, i])
                for i in range(num_conditions)
            ) / num_conditions
            
            total_loss += loss.item()
            
            # Get predictions and probabilities
            batch_preds = model.get_predictions(logits)
            batch_probs = model.get_probabilities(logits)
            batch_labels = labels.cpu().numpy()
            
            all_preds.append(batch_preds)
            all_probs.append(batch_probs)
            all_labels.append(batch_labels)
            
            pbar.update(1)
    
    # Concatenate all outputs
    all_preds = np.concatenate(all_preds, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # Calculate metrics
    from utils import calculate_metrics
    metrics = calculate_metrics(all_labels, all_preds, condition_names)
    
    avg_loss = total_loss / len(val_loader)
    
    return avg_loss, metrics, all_preds, all_probs, all_labels


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min"
    ) -> None:
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as an improvement
            mode: "min" for loss, "max" for metrics
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.should_stop = False
    
    def __call__(self, value: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            value: Current metric value
            
        Returns:
            True if training should stop
        """
        if self.best_value is None:
            self.best_value = value
        else:
            if self.mode == "min":
                improvement = self.best_value - value > self.min_delta
            else:  # max
                improvement = value - self.best_value > self.min_delta
            
            if improvement:
                self.best_value = value
                self.counter = 0
            else:
                self.counter += 1
        
        self.should_stop = self.counter >= self.patience
        return self.should_stop
