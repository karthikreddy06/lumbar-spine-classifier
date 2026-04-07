"""
Dataset class for lumbar spine MRI classification.
Loads images and returns (image, label) tuples.
"""

import os
from typing import Tuple
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class LumbarSpineDataset(Dataset):
    """
    Dataset for lumbar spine classification.
    
    CSV format expected:
        image_path,condition_id,severity_id
    
    Where:
        condition_id: 0-4 (5 spine conditions)
        severity_id: 0-2 (Normal/Mild, Moderate, Severe)
    
    Output label = condition_id * 3 + severity_id (0-14)
    """
    
    def __init__(
        self,
        csv_path: str,
        image_dir: str = None,
        image_size: int = 224,
        augment: bool = False
    ) -> None:
        """
        Args:
            csv_path: Path to CSV with image_path, condition_id, severity_id
            image_dir: Base directory for images (if paths in CSV are relative)
            image_size: Target image size
            augment: Whether to apply augmentations
        """
        self.csv_path = csv_path
        self.image_dir = image_dir if image_dir else os.path.dirname(csv_path)
        self.image_size = image_size
        self.augment = augment
        
        # Load CSV
        self.df = pd.read_csv(csv_path)
        
        # Extract data
        self.image_paths = self.df.iloc[:, 0].values
        self.condition_ids = self.df.iloc[:, 1].values.astype(np.int64)
        self.severity_ids = self.df.iloc[:, 2].values.astype(np.int64)
        
        # Convert to single label (0-14)
        self.labels = self.condition_ids * 3 + self.severity_ids
        
        # Setup transforms
        if augment:
            self.transforms = self._get_train_transforms()
        else:
            self.transforms = self._get_val_transforms()
    
    def _get_train_transforms(self) -> A.Compose:
        """Training transforms with augmentation."""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def _get_val_transforms(self) -> A.Compose:
        """Validation transforms (no augmentation)."""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get image and label.
        
        Returns:
            (image: Tensor[3, H, W], label: int)
        """
        # Get image path
        img_path_rel = self.image_paths[idx]
        if os.path.isabs(img_path_rel):
            img_path = img_path_rel
        else:
            img_path = os.path.join(self.image_dir, img_path_rel)
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            print(f"⚠ Failed to load: {img_path}")
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        image = self.transforms(image=image)["image"]
        
        # Get label
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, label
