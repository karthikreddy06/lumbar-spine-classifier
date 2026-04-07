"""
Model architecture for lumbar spine classification.
Uses EfficientNet backbone with single output head for 15-class classification.
"""

import torch
import torch.nn as nn
import timm


class LumbarSpineClassifier(nn.Module):
    """
    Multi-class classification model for lumbar spine conditions.
    
    15 output classes: 5 conditions × 3 severity levels
    Output encoding: class_id = condition_id * 3 + severity_id
    """
    
    def __init__(
        self,
        backbone_name: str = "efficientnet_b3",
        num_classes: int = 15,
        pretrained: bool = True,
        dropout_rate: float = 0.3
    ) -> None:
        """
        Initialize model.
        
        Args:
            backbone_name: EfficientNet variant (e.g., "efficientnet_b3")
            num_classes: Number of output classes (default: 15)
            pretrained: Use ImageNet pretrained weights
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        # Load backbone from timm
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        self.feature_dim = self.backbone.num_features
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input images (B, 3, H, W)
            
        Returns:
            Logits (B, 15) before softmax
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
