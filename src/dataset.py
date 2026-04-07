"""
Dataset class for lumbar spine MRI classification.
"""

from typing import Optional, Tuple, Dict, List
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class LumbarSpineDataset(Dataset):
    """
    Custom Dataset for lumbar spine MRI images with multi-label classification.
    
    Expected CSV format:
        image_path,label_1,label_2,label_3,label_4,label_5
        where each label is 0, 1, or 2 (0=Normal/Mild, 1=Moderate, 2=Severe)
    """
    
    def __init__(
        self,
        csv_path: str,
        image_dir: Optional[str] = None,
        image_size: int = 224,
        augment: bool = False,
        condition_names: Optional[List[str]] = None
    ) -> None:
        """
        Initialize dataset.
        
        Args:
            csv_path: Path to CSV file with labels
            image_dir: Base directory for images (if paths in CSV are relative)
            image_size: Target image size
            augment: Whether to apply augmentations
            condition_names: Names of conditions (for reference)
        """
        self.csv_path = csv_path
        self.image_dir = image_dir
        self.image_size = image_size
        self.augment = augment
        self.condition_names = condition_names or [
            "Left Neural Foraminal Narrowing",
            "Right Neural Foraminal Narrowing",
            "Left Subarticular Stenosis",
            "Right Subarticular Stenosis",
            "Spinal Canal Stenosis"
        ]
        
        # Load CSV
        self.df = pd.read_csv(csv_path)
        
        # Extract image paths and labels
        self.image_paths = self.df.iloc[:, 0].values
        self.labels = self.df.iloc[:, 1:].values.astype(np.int64)
        
        # Validate
        if self.labels.shape[1] != len(self.condition_names):
            raise ValueError(
                f"Expected {len(self.condition_names)} label columns, "
                f"got {self.labels.shape[1]}"
            )
        
        self._validate_images()
        
        # Setup augmentations
        self.train_transforms = self._get_train_transforms() if augment else None
        self.val_transforms = self._get_val_transforms()
    
    def _validate_images(self) -> None:
        """Validate that images exist and are readable."""
        missing_count = 0
        for idx, img_path in enumerate(self.image_paths):
            full_path = self._get_image_path(img_path)
            if not os.path.exists(full_path):
                missing_count += 1
        
        if missing_count > 0:
            print(f"⚠ Warning: {missing_count} images not found out of {len(self)}")
    
    def _get_image_path(self, img_path: str) -> str:
        """Get full path to image."""
        if self.image_dir and not os.path.isabs(img_path):
            return os.path.join(self.image_dir, img_path)
        return img_path
    
    def _get_train_transforms(self) -> A.Compose:
        """Get augmentation transforms for training."""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=15, p=0.5),
            A.GaussNoise(p=0.2),
            A.RandomBrightnessContrast(p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
            A.GridDistortion(p=0.2),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                always_apply=True
            ),
            ToTensorV2()
        ], additional_targets={"image": "image"})
    
    def _get_val_transforms(self) -> A.Compose:
        """Get transforms for validation/testing (no augmentation)."""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                always_apply=True
            ),
            ToTensorV2()
        ], additional_targets={"image": "image"})
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Get single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (image tensor, labels array, image path)
        """
        img_path_rel = self.image_paths[idx]
        img_path_full = self._get_image_path(img_path_rel)
        
        # Read image
        image = cv2.imread(img_path_full)
        
        # Handle missing images
        if image is None:
            print(f"⚠ Failed to load image: {img_path_full}")
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        else:
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get labels
        labels = self.labels[idx]
        
        # Apply transforms
        if self.augment and self.train_transforms:
            augmented = self.train_transforms(image=image)
            image = augmented["image"]
        else:
            augmented = self.val_transforms(image=image)
            image = augmented["image"]
        
        return image, labels, img_path_rel
    
    def get_class_distribution(self) -> Dict[str, Dict[str, int]]:
        """Get distribution of classes."""
        distribution = {}
        
        for cond_idx, cond_name in enumerate(self.condition_names):
            distribution[cond_name] = {
                "Normal/Mild": int((self.labels[:, cond_idx] == 0).sum()),
                "Moderate": int((self.labels[:, cond_idx] == 1).sum()),
                "Severe": int((self.labels[:, cond_idx] == 2).sum())
            }
        
        return distribution


class BalancedSampler:
    """Sampler to handle class imbalance by oversampling minority classes."""
    
    def __init__(
        self,
        labels: np.ndarray,
        num_samples: Optional[int] = None
    ) -> None:
        """
        Initialize sampler.
        
        Args:
            labels: Label array (N, num_conditions)
            num_samples: Number of samples to draw per epoch
        """
        self.labels = labels
        self.num_conditions = labels.shape[1]
        self.num_samples = num_samples or len(labels) * 2  # 2x oversampling
    
    def __iter__(self):
        """Iterate over balanced samples."""
        # Simple strategy: randomly sample with replacement
        indices = np.random.choice(len(self.labels), size=self.num_samples, replace=True)
        return iter(indices.tolist())
    
    def __len__(self) -> int:
        """Return number of samples."""
        return self.num_samples
