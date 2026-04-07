"""
Model architecture for lumbar spine classification using EfficientNet.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import timm
from torch.nn import functional as F


class LumbarSpineClassifier(nn.Module):
    """
    Multi-label classification model for lumbar spine degenerative conditions.
    Uses EfficientNet backbone with custom classification heads.
    """
    
    def __init__(
        self,
        backbone_name: str = "efficientnet_b3",
        num_conditions: int = 5,
        num_classes_per_condition: int = 3,
        pretrained: bool = True,
        dropout_rate: float = 0.3
    ) -> None:
        """
        Initialize the model.
        
        Args:
            backbone_name: Name of EfficientNet variant (e.g., "efficientnet_b3")
            num_conditions: Number of spine conditions to classify
            num_classes_per_condition: Number of severity levels (3: Normal/Mild, Moderate, Severe)
            pretrained: Whether to use pretrained weights
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        # Load backbone from timm
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        # Get feature dimension from backbone
        self.feature_dim = self.backbone.num_features
        
        # Store config
        self.num_conditions = num_conditions
        self.num_classes_per_condition = num_classes_per_condition
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Dropout and batch norm
        self.dropout = nn.Dropout(dropout_rate)
        self.bn = nn.BatchNorm1d(self.feature_dim)
        
        # Condition-specific classification heads
        self.condition_heads = nn.ModuleList([
            self._build_classification_head(self.feature_dim, num_classes_per_condition)
            for _ in range(num_conditions)
        ])
    
    def _build_classification_head(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 512
    ) -> nn.Sequential:
        """
        Build classification head for a condition.
        
        Args:
            input_dim: Input feature dimension
            num_classes: Number of output classes
            hidden_dim: Hidden layer dimension
            
        Returns:
            Sequential model for classification head
        """
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.
        
        Args:
            x: Input images (B, 3, H, W)
            
        Returns:
            Tuple of logits for each condition (B, 3) each
        """
        # Backbone feature extraction
        features = self.backbone(x)  # (B, feature_dim, H, W)
        
        # Global average pooling
        features = self.global_pool(features)  # (B, feature_dim, 1, 1)
        features = features.view(features.size(0), -1)  # (B, feature_dim)
        
        # Apply batch norm and dropout
        features = self.bn(features)
        features = self.dropout(features)
        
        # Classification heads for each condition
        logits = tuple(head(features) for head in self.condition_heads)
        
        return logits
    
    def get_predictions(
        self,
        logits: Tuple[torch.Tensor, ...]
    ) -> np.ndarray:
        """
        Convert logits to class predictions.
        
        Args:
            logits: Tuple of prediction logits
            
        Returns:
            Array of predictions (B, num_conditions)
        """
        batch_size = logits[0].shape[0]
        predictions = np.zeros((batch_size, self.num_conditions), dtype=np.int64)
        
        for i, logit in enumerate(logits):
            predictions[:, i] = logit.argmax(dim=1).cpu().numpy()
        
        return predictions
    
    def get_probabilities(
        self,
        logits: Tuple[torch.Tensor, ...]
    ) -> np.ndarray:
        """
        Convert logits to probabilities.
        
        Args:
            logits: Tuple of prediction logits
            
        Returns:
            Array of probabilities (B, num_conditions, num_classes)
        """
        batch_size = logits[0].shape[0]
        probabilities = np.zeros(
            (batch_size, self.num_conditions, self.num_classes_per_condition),
            dtype=np.float32
        )
        
        for i, logit in enumerate(logits):
            probs = F.softmax(logit, dim=1).cpu().detach().numpy()
            probabilities[:, i, :] = probs
        
        return probabilities
    
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("✓ Backbone frozen")
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("✓ Backbone unfrozen")
    
    def freeze_backbone_partial(self, num_layers_to_unfreeze: int = 2) -> None:
        """
        Partially unfreeze backbone (fine-tune last N layers).
        
        Args:
            num_layers_to_unfreeze: Number of blocks to unfreeze
        """
        # Freeze all
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Unfreeze last N blocks (EfficientNet has 8 blocks + stem)
        blocks = list(self.backbone.blocks)
        for block in blocks[-num_layers_to_unfreeze:]:
            for param in block.parameters():
                param.requires_grad = True
        
        print(f"✓ Backbone partially unfrozen (last {num_layers_to_unfreeze} blocks)")


class GradCAMVisualizer:
    """Grad-CAM implementation for visualizing model predictions."""
    
    def __init__(
        self,
        model: LumbarSpineClassifier,
        target_layer: str = "blocks.6"
    ) -> None:
        """
        Initialize Grad-CAM.
        
        Args:
            model: Model to visualize
            target_layer: Name of layer to visualize
        """
        self.model = model
        self.feature_maps = None
        self.gradients = None
        
        # Register hooks
        self._register_hooks(target_layer)
    
    def _register_hooks(self, target_layer: str) -> None:
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.feature_maps = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Navigate to the target layer
        target_module = self.model.backbone
        for attr in target_layer.split("."):
            target_module = getattr(target_module, attr)
        
        target_module.register_forward_hook(forward_hook)
        target_module.register_backward_hook(backward_hook)
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        condition_idx: int,
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM for a specific condition.
        
        Args:
            input_tensor: Input image tensor
            condition_idx: Index of condition to visualize
            class_idx: Class index (if None, use predicted class)
            
        Returns:
            CAM array (H, W)
        """
        # Forward pass
        self.model.eval()
        logits = self.model(input_tensor)
        
        # Get target class
        if class_idx is None:
            class_idx = logits[condition_idx].argmax(dim=1).item()
        
        # Backward pass
        score = logits[condition_idx][:, class_idx].sum()
        self.model.zero_grad()
        score.backward()
        
        # Compute CAM
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.feature_maps).sum(dim=1).squeeze(0)
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        
        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
