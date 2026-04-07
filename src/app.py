"""
Streamlit app for lumbar spine classification inference and demo.

Run with: streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    IMAGE_SIZE, BEST_MODEL_PATH, SPINE_CONDITIONS,
    NUM_CONDITIONS, NUM_CLASSES_PER_CONDITION
)
from model import LumbarSpineClassifier
from utils import get_device, set_seed
from src.inference import Predictor


# Page config
st.set_page_config(
    page_title="Lumbar Spine Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if "predictor" not in st.session_state:
    set_seed(42)
    device = get_device()
    st.session_state.predictor = Predictor(model_path=BEST_MODEL_PATH, device=device)

if "predictions" not in st.session_state:
    st.session_state.predictions = None

if "image_path" not in st.session_state:
    st.session_state.image_path = None


def plot_probabilities(predictions: dict) -> plt.Figure:
    """Plot probability distributions for all conditions."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    severity_levels = ["Normal/Mild", "Moderate", "Severe"]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    
    for idx, (condition, result) in enumerate(predictions.items()):
        if idx < len(axes):
            probs = result["probabilities"]
            labels = list(probs.keys())
            values = list(probs.values())
            
            bars = axes[idx].bar(labels, values, color=colors, alpha=0.7, edgecolor="black")
            axes[idx].set_ylim([0, 1])
            axes[idx].set_ylabel("Probability")
            axes[idx].set_title(condition, fontweight="bold", fontsize=10)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                axes[idx].text(
                    bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2%}',
                    ha='center', va='bottom', fontweight='bold'
                )
            
            # Highlight predicted class
            predicted_idx = severity_levels.index(result["predicted_severity"])
            axes[idx].axvline(x=predicted_idx, color='red', linestyle='--', linewidth=2, alpha=0.5)
    
    # Hide extra subplots
    if len(predictions) < len(axes):
        axes[-1].axis("off")
    
    plt.tight_layout()
    return fig


def display_prediction_summary(predictions: dict, col: st.delta_generator.DeltaGenerator) -> None:
    """Display prediction summary with color coding."""
    severity_colors = {
        "Normal/Mild": "🟢",
        "Moderate": "🟡",
        "Severe": "🔴"
    }
    
    with col:
        st.subheader("📊 Classification Results")
        
        for condition, result in predictions.items():
            severity = result["predicted_severity"]
            confidence = result["confidence"]
            
            emoji = severity_colors.get(severity, "❓")
            
            # Create styled display
            st.markdown(f"""
            <div class="metric-box">
                <strong>{condition}</strong><br>
                {emoji} <strong>{severity}</strong> (Confidence: {confidence:.1%})
            </div>
            """, unsafe_allow_html=True)


def main():
    """Main app function."""
    st.title("🧠 Lumbar Spine Degenerative Classification")
    st.markdown("""
    AI-powered classification system for lumbar spine MRI images.
    Detects and grades neurological and structural abnormalities.
    """)
    
    # Sidebar
    st.sidebar.markdown("## ⚙️ Settings")
    
    upload_type = st.sidebar.radio(
        "Select input type:",
        ["Upload Image", "Demo Mode"]
    )
    
    # Main content
    if upload_type == "Upload Image":
        st.markdown("### 📁 Upload MRI Image")
        
        col1, col2 = st.columns(2)
        
        with col1:
            uploaded_file = st.file_uploader(
                "Choose an MRI image",
                type=["jpg", "jpeg", "png", "dcm"],
                help="Supported formats: JPG, PNG, DICOM"
            )
        
        with col2:
            st.markdown("")
            st.markdown("")
            run_inference = st.button("🔍 Run Analysis", use_container_width=True)
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            
            col1, col2 = st.columns([1, 1.5])
            
            with col1:
                st.markdown("### 📸 Input Image")
                st.image(image, use_column_width=True)
            
            # Run inference
            if run_inference:
                with st.spinner("🔄 Running analysis..."):
                    # Save temporary file
                    temp_path = f"/tmp/{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Get predictions
                    predictions = st.session_state.predictor.predict_image(temp_path)
                    st.session_state.predictions = predictions
            
            with col2:
                if st.session_state.predictions:
                    display_prediction_summary(st.session_state.predictions, st)
        
        # Display results
        if st.session_state.predictions:
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📈 Probability Distribution")
                fig = plot_probabilities(st.session_state.predictions)
                st.pyplot(fig)
            
            with col2:
                st.markdown("### 📋 Detailed Predictions")
                
                for condition, result in st.session_state.predictions.items():
                    with st.expander(f"ℹ️ {condition}", expanded=False):
                        st.write(f"**Predicted Class:** {result['predicted_severity']}")
                        st.write(f"**Confidence:** {result['confidence']:.1%}")
                        
                        # Probability breakdown
                        st.write("**Class Probabilities:**")
                        for severity, prob in result["probabilities"].items():
                            st.metric(severity, f"{prob:.1%}")
    
    else:  # Demo Mode
        st.markdown("### 🎬 Demo Mode")
        st.info("""
        This demo shows how the system works with sample predictions.
        Upload a real MRI image to see actual results.
        """)
        
        # Create demo predictions
        demo_predictions = {
            condition: {
                "predicted_severity": np.random.choice(["Normal/Mild", "Moderate", "Severe"]),
                "confidence": np.random.uniform(0.6, 0.99),
                "probabilities": {
                    "Normal/Mild": np.random.uniform(0, 0.5),
                    "Moderate": np.random.uniform(0, 0.5),
                    "Severe": np.random.uniform(0, 0.5)
                }
            }
            for condition in SPINE_CONDITIONS
        }
        
        # Normalize probabilities
        for condition in demo_predictions:
            probs = demo_predictions[condition]["probabilities"]
            total = sum(probs.values())
            for key in probs:
                probs[key] /= total
        
        col1, col2 = st.columns([1, 1.5])
        
        with col1:
            st.markdown("### 📸 Sample MRI Image")
            # Create a sample image
            sample_img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
            st.image(sample_img, use_column_width=True)
        
        with col2:
            display_prediction_summary(demo_predictions, st)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Probability Distribution")
            fig = plot_probabilities(demo_predictions)
            st.pyplot(fig)
        
        with col2:
            st.markdown("### 📋 Detailed Predictions")
            
            for condition, result in demo_predictions.items():
                with st.expander(f"ℹ️ {condition}", expanded=False):
                    st.write(f"**Predicted Class:** {result['predicted_severity']}")
                    st.write(f"**Confidence:** {result['confidence']:.1%}")
                    
                    st.write("**Class Probabilities:**")
                    for severity, prob in result["probabilities"].items():
                        st.metric(severity, f"{prob:.1%}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
    <small>Lumbar Spine Classification System | EfficientNet-B3 | Multi-label Classification</small>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
