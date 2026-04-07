"""
Simple inference script for single image prediction.
"""

import argparse
import os
import torch
import cv2
import numpy as np
from pathlib import Path

from config import *
from model import LumbarSpineClassifier
from utils import get_device, set_seed


class Predictor:
    """Simple predictor for lumbar spine classification."""
    
    def __init__(self, model_path: str, device=None):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model
            device: Device (auto-detected if None)
        """
        self.device = device or get_device()
        
        # Load model
        self.model = LumbarSpineClassifier(
            backbone_name=MODEL_NAME,
            num_classes=NUM_CLASSES,
            pretrained=False
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Model loaded from {model_path}")
    
    def predict_image(self, image_path: str) -> dict:
        """
        Predict class for single image.
        
        Args:
            image_path: Path to image
            
        Returns:
            Dict with predictions and probabilities
        """
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = image.astype(np.float32) / 255.0
        
        # Normalize (ImageNet stats)
        image[:, :, 0] = (image[:, :, 0] - 0.485) / 0.229
        image[:, :, 1] = (image[:, :, 1] - 0.456) / 0.224
        image[:, :, 2] = (image[:, :, 2] - 0.406) / 0.225
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        image = image.to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(image)
            probs = torch.softmax(logits, dim=1)
            pred_class = logits.argmax(dim=1).item()
            pred_prob = probs[0, pred_class].item()
        
        # Decode prediction
        condition_id = pred_class // 3
        severity_id = pred_class % 3
        
        condition = SPINE_CONDITIONS[condition_id]
        severity = SEVERITY_LEVELS[severity_id]
        
        return {
            "class_id": pred_class,
            "condition": condition,
            "severity": severity,
            "confidence": pred_prob,
            "probabilities": probs[0].cpu().numpy()
        }


def main():
    parser = argparse.ArgumentParser(description="Predict lumbar spine condition")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--model", type=str, default=str(BEST_MODEL_PATH), help="Path to model")
    args = parser.parse_args()
    
    # Setup
    set_seed(RANDOM_SEED)
    device = get_device()
    
    print("="*60)
    print("🧠 LUMBAR SPINE CLASSIFICATION - INFERENCE")
    print("="*60)
    
    # Predict
    predictor = Predictor(args.model, device)
    result = predictor.predict_image(args.image)
    
    print(f"\n📋 Prediction Results:")
    print(f"  Condition: {result['condition']}")
    print(f"  Severity:  {result['severity']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print("="*60)


if __name__ == "__main__":
    main()
