"""
Inference script for single image prediction and analysis.
"""

import sys
from pathlib import Path
from typing import Tuple, Dict
import argparse

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    IMAGE_SIZE, BEST_MODEL_PATH, SPINE_CONDITIONS,
    NUM_CONDITIONS, NUM_CLASSES_PER_CONDITION
)
from model import LumbarSpineClassifier, GradCAMVisualizer
from utils import get_device, load_checkpoint, set_seed


class Predictor:
    """Single image predictor."""
    
    def __init__(
        self,
        model_path: str = BEST_MODEL_PATH,
        device: Optional[torch.device] = None
    ) -> None:
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model
            device: Device to use
        """
        self.device = device or get_device()
        
        # Load model
        self.model = LumbarSpineClassifier(
            num_conditions=NUM_CONDITIONS,
            num_classes_per_condition=NUM_CLASSES_PER_CONDITION
        )
        
        # Load checkpoint
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"✓ Model loaded from {model_path}")
        except Exception as e:
            print(f"⚠ Could not load checkpoint: {e}")
            print("  Using randomly initialized model for demo")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Create Grad-CAM visualizer
        self.grad_cam = GradCAMVisualizer(self.model, target_layer="blocks.6")
        
        # Transforms
        self.transforms = A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                always_apply=True
            ),
            ToTensorV2()
        ])
        
        # Severity levels
        self.severity_levels = ["Normal/Mild", "Moderate", "Severe"]
    
    def predict_image(
        self,
        image_path: str
    ) -> Dict[str, Dict[str, float]]:
        """
        Predict on single image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with predictions for each condition
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        augmented = self.transforms(image=image)
        image_tensor = augmented["image"].unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(image_tensor)
        
        # Process results
        results = {}
        for cond_idx, cond_name in enumerate(SPINE_CONDITIONS):
            logit = logits[cond_idx]
            probs = torch.softmax(logit, dim=1)[0]
            
            predicted_class = probs.argmax().item()
            predicted_severity = self.severity_levels[predicted_class]
            confidence = probs[predicted_class].item()
            
            results[cond_name] = {
                "predicted_severity": predicted_severity,
                "confidence": float(confidence),
                "probabilities": {
                    severity: float(prob)
                    for severity, prob in zip(self.severity_levels, probs.cpu().numpy())
                }
            }
        
        return results
    
    def predict_with_explanations(
        self,
        image_path: str
    ) -> Tuple[Dict, Dict[str, np.ndarray]]:
        """
        Predict with Grad-CAM explanations.
        
        Args:
            image_path: Path to image
            
        Returns:
            Tuple of (predictions, grad_cams)
        """
        # Load and transform image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb = image.copy()
        
        # Apply transforms
        augmented = self.transforms(image=image)
        image_tensor = augmented["image"].unsqueeze(0).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            logits = self.model(image_tensor)
        
        predictions = {}
        grad_cams = {}
        
        for cond_idx, cond_name in enumerate(SPINE_CONDITIONS):
            logit = logits[cond_idx]
            probs = torch.softmax(logit, dim=1)[0]
            
            predicted_class = probs.argmax().item()
            predicted_severity = self.severity_levels[predicted_class]
            confidence = probs[predicted_class].item()
            
            predictions[cond_name] = {
                "predicted_severity": predicted_severity,
                "confidence": float(confidence),
                "probabilities": {
                    severity: float(prob)
                    for severity, prob in zip(self.severity_levels, probs.cpu().numpy())
                }
            }
            
            # Generate Grad-CAM
            try:
                cam = self.grad_cam.generate_cam(image_tensor, cond_idx, predicted_class)
                grad_cams[cond_name] = cam
            except Exception as e:
                print(f"⚠ Could not generate Grad-CAM for {cond_name}: {e}")
        
        return predictions, grad_cams
    
    def generate_report(
        self,
        image_path: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate text report for image.
        
        Args:
            image_path: Path to image
            output_path: Optional path to save report
            
        Returns:
            Report as string
        """
        predictions = self.predict_image(image_path)
        
        report = f"""
╔════════════════════════════════════════════════╗
║     LUMBAR SPINE CLASSIFICATION REPORT         ║
╚════════════════════════════════════════════════╝

Image: {image_path}

PREDICTIONS BY CONDITION:
────────────────────────────────────────────────

"""
        
        for cond_name, result in predictions.items():
            report += f"\n📌 {cond_name}\n"
            report += f"   Predicted Severity: {result['predicted_severity']}\n"
            report += f"   Confidence: {result['confidence']:.1%}\n"
            report += f"   Probabilities:\n"
            for severity, prob in result["probabilities"].items():
                bar_length = int(prob * 20)
                bar = "█" * bar_length + "░" * (20 - bar_length)
                report += f"      {severity:12} [{bar}] {prob:.1%}\n"
        
        report += "\n" + "="*48 + "\n"
        
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
            print(f"✓ Report saved to {output_path}")
        
        return report


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description="Inference for lumbar spine classifier")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--model", type=str, default=BEST_MODEL_PATH, help="Path to model checkpoint")
    parser.add_argument("--report", type=str, default=None, help="Save report to file")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM visualizations")
    
    args = parser.parse_args()
    
    set_seed(42)
    device = get_device()
    
    print("\n" + "="*60)
    print("🧠 Lumbar Spine Classification - Inference")
    print("="*60 + "\n")
    
    # Create predictor
    predictor = Predictor(model_path=args.model, device=device)
    
    # Generate report
    report = predictor.generate_report(args.image, args.report)
    print(report)
    
    # Generate Grad-CAM if requested
    if args.gradcam:
        print("\n🔍 Generating Grad-CAM visualizations...")
        try:
            predictions, grad_cams = predictor.predict_with_explanations(args.image)
            print(f"✓ Generated {len(grad_cams)} Grad-CAM visualizations")
        except Exception as e:
            print(f"⚠ Could not generate Grad-CAM: {e}")


if __name__ == "__main__":
    main()
