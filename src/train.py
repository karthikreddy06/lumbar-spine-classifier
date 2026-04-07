"""
Simplified training script for lumbar spine classification.
Handles 15-class single-label classification.
"""

import sys
from pathlib import Path
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import *
from dataset import LumbarSpineDataset
from model import LumbarSpineClassifier
from utils import get_device, set_seed


class Trainer:
    """Simple trainer for 15-class classification."""
    
    def __init__(self, model, device, criterion, optimizer):
        self.model = model
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.best_loss = float('inf')
        self.patience_counter = 0
    
    def train_epoch(self, train_loader):
        """Train one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({"loss": loss.item(), "acc": correct / total})
        
        return total_loss / len(train_loader), correct / total
    
    def val_epoch(self, val_loader):
        """Validate one epoch."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                _, predicted = logits.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
        
        return total_loss / len(val_loader), correct / total
    
    def train(self, train_loader, val_loader, epochs, save_dir):
        """Full training loop."""
        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            print(f"Train Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
            
            # Validate
            val_loss, val_acc = self.val_epoch(val_loader)
            print(f"Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")
            
            # Save best model
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.patience_counter = 0
                best_path = save_dir / "best_model.pth"
                torch.save(self.model.state_dict(), best_path)
                print(f"✓ Best model saved: {best_path}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= PATIENCE:
                    print(f"✓ Early stopping at epoch {epoch+1}")
                    break


def main():
    parser = argparse.ArgumentParser(description="Train lumbar spine classifier")
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV with labels")
    parser.add_argument("--image-dir", type=str, required=True, help="Directory with images")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    device = get_device()
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    print("="*60)
    print("🧠 LUMBAR SPINE CLASSIFICATION TRAINING")
    print("="*60)
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    
    # Load dataset
    print(f"\n📂 Loading dataset from {args.csv}")
    dataset = LumbarSpineDataset(
        csv_path=args.csv,
        image_dir=args.image_dir,
        image_size=IMAGE_SIZE,
        augment=False
    )
    print(f"✓ Dataset size: {len(dataset)}")
    
    # Split data
    val_size = int(len(dataset) * VAL_SPLIT)
    test_size = int(len(dataset) * TEST_SPLIT)
    train_size = len(dataset) - val_size - test_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    print(f"✓ Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Enable augmentation for training
    train_dataset.dataset.augment = True
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    # Create model
    print(f"\n🤖 Creating model: {MODEL_NAME}")
    model = LumbarSpineClassifier(
        backbone_name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        pretrained=PRETRAINED,
        dropout_rate=DROPOUT_RATE
    )
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,} (trainable: {trainable_params:,})")
    
    # Create optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    
    # Train
    trainer = Trainer(model, device, criterion, optimizer)
    trainer.train(train_loader, val_loader, args.epochs, OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("✓ Training complete!")
    print(f"✓ Best model saved to: {OUTPUT_DIR / 'best_model.pth'}")
    print("="*60)


if __name__ == "__main__":
    main()
