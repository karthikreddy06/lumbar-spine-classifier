"""
Training script for lumbar spine classification model.
"""

import sys
from pathlib import Path
from typing import Tuple, List
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import *
from dataset import LumbarSpineDataset, BalancedSampler
from model import LumbarSpineClassifier
from validate import validate, EarlyStopping
from utils import (
    set_seed,
    get_device,
    save_checkpoint,
    load_checkpoint,
    get_class_weights,
    plot_confusion_matrices,
    plot_training_history,
    log_metrics,
    ensure_dir
)


def create_data_loaders(
    csv_path: str,
    image_dir: str,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    val_split: float = VAL_SPLIT,
    test_split: float = TEST_SPLIT,
    use_weighted_sampler: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader, np.ndarray]:
    """
    Create train, val, and test data loaders.
    
    Args:
        csv_path: Path to CSV with labels
        image_dir: Directory with images
        batch_size: Batch size
        num_workers: Number of workers
        val_split: Validation split ratio
        test_split: Test split ratio
        use_weighted_sampler: Whether to use balanced sampler
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_weights)
    """
    print(f"📂 Loading dataset from {csv_path}")
    
    # Load full dataset
    full_dataset = LumbarSpineDataset(
        csv_path=csv_path,
        image_dir=image_dir,
        image_size=IMAGE_SIZE,
        augment=False,
        condition_names=SPINE_CONDITIONS
    )
    
    print(f"✓ Dataset size: {len(full_dataset)}")
    
    # Print class distribution
    print("\n📊 Class Distribution:")
    distribution = full_dataset.get_class_distribution()
    for condition, classes in distribution.items():
        print(f"  {condition}:")
        for severity, count in classes.items():
            print(f"    - {severity}: {count}")
    
    # Split into train + val, then test
    train_val_size = int(len(full_dataset) * (1 - test_split))
    test_size = len(full_dataset) - train_val_size
    
    train_val_dataset, test_dataset = random_split(
        full_dataset,
        [train_val_size, test_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    
    # Split train_val into train and val
    val_size = int(train_val_size * val_split)
    train_size = train_val_size - val_size
    
    train_dataset, val_dataset = random_split(
        train_val_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    
    print(f"\n✓ Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Enable augmentation for train dataset
    train_dataset.dataset.augment = True
    
    # Calculate class weights
    train_labels = full_dataset.labels[train_dataset.indices]
    class_weights = get_class_weights(train_labels, NUM_CLASSES_PER_CONDITION)
    
    # Create data loaders
    if use_weighted_sampler:
        sampler = BalancedSampler(train_labels)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=PIN_MEMORY
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=PIN_MEMORY
        )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY
    )
    
    return train_loader, val_loader, test_loader, class_weights


def create_loss_functions(
    num_conditions: int = NUM_CONDITIONS,
    class_weights: Optional[torch.Tensor] = None,
    device: torch.device = None
) -> List[nn.CrossEntropyLoss]:
    """
    Create loss functions for each condition with class weights.
    
    Args:
        num_conditions: Number of conditions
        class_weights: Weights for each class
        device: Device to place weights on
        
    Returns:
        List of loss functions
    """
    losses = []
    
    for i in range(num_conditions):
        if class_weights is not None:
            weight = class_weights[i].to(device)
            loss = nn.CrossEntropyLoss(weight=weight)
        else:
            loss = nn.CrossEntropyLoss()
        
        losses.append(loss)
    
    return losses


def create_optimizer_and_scheduler(
    model: nn.Module,
    num_epochs: int,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    optimizer_type: str = OPTIMIZER,
    scheduler_type: str = SCHEDULER
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """
    Create optimizer and learning rate scheduler.
    
    Args:
        model: Model to optimize
        num_epochs: Total number of epochs
        learning_rate: Learning rate
        weight_decay: Weight decay
        optimizer_type: Type of optimizer
        scheduler_type: Type of scheduler
        
    Returns:
        Tuple of (optimizer, scheduler)
    """
    if optimizer_type.lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    
    if scheduler_type.lower() == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif scheduler_type.lower() == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    else:
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    
    return optimizer, scheduler


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: List[nn.Module],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    num_conditions: int = NUM_CONDITIONS
) -> float:
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        criterion: Loss functions
        optimizer: Optimizer
        device: Device to use
        scaler: AMP gradient scaler
        num_conditions: Number of conditions
        
    Returns:
        Average loss for epoch
    """
    model.train()
    total_loss = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels, _ in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if scaler is not None:
            with autocast():
                logits = model(images)
                loss = sum(
                    criterion[i](logits[i], labels[:, i])
                    for i in range(num_conditions)
                ) / num_conditions
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = sum(
                criterion[i](logits[i], labels[:, i])
                for i in range(num_conditions)
            ) / num_conditions
            
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        pbar.update(1)
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: List[nn.Module],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: torch.device,
    num_epochs: int = EPOCHS,
    patience: int = PATIENCE,
    num_conditions: int = NUM_CONDITIONS,
    use_mixed_precision: bool = USE_MIXED_PRECISION
) -> dict:
    """
    Full training loop.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss functions
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to use
        num_epochs: Number of epochs
        patience: Early stopping patience
        num_conditions: Number of conditions
        use_mixed_precision: Whether to use mixed precision training
        
    Returns:
        Dictionary with training history
    """
    early_stop = EarlyStopping(patience=patience, mode="min")
    scaler = GradScaler() if use_mixed_precision else None
    
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_f1_macro": [],
        "learning_rate": []
    }
    
    best_val_loss = float("inf")
    
    for epoch in range(num_epochs):
        print(f"\n[Epoch {epoch+1}/{num_epochs}]")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler, num_conditions
        )
        
        # Validate
        val_loss, metrics, _, _ = validate(
            model, val_loader, criterion, device, num_conditions, SPINE_CONDITIONS
        )
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1_macro"].append(metrics.get("f1_macro", 0))
        history["learning_rate"].append(optimizer.param_groups[0]["lr"])
        
        # Log metrics
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss: {val_loss:.6f}")
        print(f"  Val F1 (Macro): {metrics.get('f1_macro', 0):.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch,
                metrics={**metrics, "train_loss": train_loss, "val_loss": val_loss},
                filepath=BEST_MODEL_PATH
            )
        
        # Save last model
        save_checkpoint(
            model, optimizer, epoch,
            metrics={**metrics, "train_loss": train_loss, "val_loss": val_loss},
            filepath=LAST_MODEL_PATH
        )
        
        # Step scheduler
        scheduler.step()
        
        # Early stopping
        if early_stop(val_loss):
            print(f"\n⏹ Early stopping triggered after {epoch+1} epochs")
            break
    
    return history


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train lumbar spine classifier")
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV with labels")
    parser.add_argument("--image-dir", type=str, required=True, help="Directory with images")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    device = get_device()
    ensure_dir(str(MODELS_DIR))
    ensure_dir(str(LOGS_DIR))
    
    print("\n" + "="*60)
    print("🧠 Lumbar Spine Classification - Training")
    print("="*60)
    
    # Create data loaders
    train_loader, val_loader, test_loader, class_weights = create_data_loaders(
        csv_path=args.csv,
        image_dir=args.image_dir,
        batch_size=args.batch_size
    )
    
    # Create model
    print(f"\n🏗 Creating model: {MODEL_NAME}")
    model = LumbarSpineClassifier(
        backbone_name=MODEL_NAME,
        num_conditions=NUM_CONDITIONS,
        num_classes_per_condition=NUM_CLASSES_PER_CONDITION,
        pretrained=PRETRAINED
    )
    model.to(device)
    
    print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create loss functions
    criterion = create_loss_functions(NUM_CONDITIONS, class_weights, device)
    
    # Create optimizer and scheduler
    optimizer, scheduler = create_optimizer_and_scheduler(
        model, args.epochs, args.lr
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        model, optimizer, start_epoch, _ = load_checkpoint(
            model, optimizer, args.resume
        )
        start_epoch += 1
    
    # Train
    print("\n🚀 Starting training...")
    history = train(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, num_epochs=args.epochs, patience=args.patience,
        num_conditions=NUM_CONDITIONS,
        use_mixed_precision=USE_MIXED_PRECISION
    )
    
    # Plot training history
    plot_training_history(history, str(LOGS_DIR / "training_history.png"))
    
    # Save history
    with open(LOGS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    
    print("\n✅ Training complete!")
    print(f"📊 Best model saved to: {BEST_MODEL_PATH}")
    print(f"📈 Training history saved to: {LOGS_DIR}")
    
    return model, history


if __name__ == "__main__":
    main()
