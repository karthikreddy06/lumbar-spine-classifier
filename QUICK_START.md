# 🚀 Quick Start Guide

Get up and running with the Lumbar Spine Classifier in 5 minutes.

## Prerequisites
- Python 3.8+
- ~5GB free disk space
- GPU recommended (CPU works but slower)

## Installation

### 1️⃣ Clone and Setup
```bash
cd lumbar-spine-classifier
python -m venv venv

# Activate virtual environment
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate.bat        # Windows PowerShell
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

⏱️ **Time: ~2 minutes** (PyTorch download takes time)

## Quick Demo (No GPU/Data Required)

### Run Example Script
```bash
python examples.py
```

This demonstrates:
- ✅ Creating a model
- ✅ Loading datasets
- ✅ Fine-tuning strategies
- ✅ Making predictions
- ✅ Calculating metrics

## Training Workflow

### 1️⃣ Prepare Your Data
```
data/
├── patient_001.jpg
├── patient_002.jpg
├── ... (your MRI images)
└── labels.csv
```

### 2️⃣ Create Labels CSV
```csv
image_path,left_nfn,right_nfn,left_sts,right_sts,scs
patient_001.jpg,0,0,1,0,0
patient_002.jpg,1,2,0,1,1
patient_003.jpg,2,2,2,2,2
```

**Labels:** 0=Normal/Mild, 1=Moderate, 2=Severe

### 3️⃣ Start Training
```bash
python src/train.py \
    --csv data/labels.csv \
    --image-dir data/ \
    --epochs 50 \
    --batch-size 32 \
    --lr 1e-3
```

📊 **Output:** Best model saved to `outputs/models/best_model.pt`

### 4️⃣ Monitor Training
Training history is saved to:
- `outputs/logs/training_history.json` - Metrics per epoch
- `outputs/logs/training_history.png` - Loss curves

## Inference

### Single Image Prediction
```bash
python src/inference.py \
    --image path/to/mri.jpg \
    --model outputs/models/best_model.pt \
    --report results.txt
```

**Output:**
```
📌 Left Neural Foraminal Narrowing
   Predicted: Moderate
   Confidence: 87.3%
   
📌 Spinal Canal Stenosis
   Predicted: Severe
   Confidence: 92.1%
   ...
```

## Web App Demo

### Launch Streamlit Interface
```bash
streamlit run src/app.py
```

Opens browser at `http://localhost:8501`

**Features:**
- 📁 Upload MRI images
- 📊 View predictions with confidence
- 📈 Probability distributions
- 🎬 Demo mode with sample predictions

## Using as Python Library

```python
from src.inference import Predictor

# Load predictor
predictor = Predictor(model_path="outputs/models/best_model.pt")

# Predict on image
results = predictor.predict_image("path/to/mri.jpg")

# Results
for condition, result in results.items():
    print(f"{condition}: {result['predicted_severity']}")
    print(f"  Confidence: {result['confidence']:.1%}")
```

## Configuration

Edit `src/config.py` for common tweaks:

```python
# Model
IMAGE_SIZE = 224              # Smaller = faster, larger = more detail
MODEL_NAME = "efficientnet_b3"  # Options: b0, b1, b2, b3, b4...

# Training
EPOCHS = 50                   # More = better but slower
BATCH_SIZE = 32               # Smaller if OOM, larger if GPU can handle
LEARNING_RATE = 1e-3          # Decrease if loss spikes

# Data splits
VAL_SPLIT = 0.2               # 80% train, 20% val
TEST_SPLIT = 0.1              # 10% test

# Early stopping
PATIENCE = 10                 # Stop if no improvement for 10 epochs
```

## Troubleshooting

### Out of Memory (OOM) Error
```bash
# Reduce batch size
python src/train.py --batch-size 8

# Or edit config.py
BATCH_SIZE = 8
```

### Images Not Loading
```bash
# Check CSV format - paths should be relative to image_dir
# Example: if images are in data/images/, use "images/patient_001.jpg"

# Or use absolute paths in CSV
```

### Model Not Downloading
```bash
# Pre-download EfficientNet
python -c "import timm; timm.create_model('efficientnet_b3', pretrained=True)"
```

### GPU Not Being Used
```bash
# Check PyTorch GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# If False, install CUDA-compatible PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Performance Tips

### For Speed
- ✅ Use smaller model: `efficientnet_b0` instead of `b3`
- ✅ Reduce image size: `IMAGE_SIZE = 192`
- ✅ Use larger batch size (if GPU memory permits)

### For Accuracy
- ✅ Use larger model: `efficientnet_b4` instead of `b3`
- ✅ Train longer: `EPOCHS = 100`
- ✅ Use data augmentation (enabled by default)
- ✅ Collect more data

### For Production
- 🔒 Freeze backbone: `model.freeze_backbone()`
- 📦 Save to ONNX: For model deployment
- 🚀 Use TensorRT: For inference acceleration

## Docker Deployment

```bash
# Build image
docker build -t lumbar-classifier .

# Run container
docker run -p 8501:8501 -v $(pwd)/data:/app/data lumbar-classifier

# With GPU
docker run --gpus all -p 8501:8501 -v $(pwd)/data:/app/data lumbar-classifier

# Or use docker-compose
docker-compose up
```

## Next Steps

1. **Prepare Data** → Collect MRI images and labels
2. **Train Model** → `python src/train.py --csv data/labels.csv --image-dir data/`
3. **Evaluate** → Check accuracy on test set
4. **Deploy** → Use Streamlit app or API
5. **Monitor** → Track performance in production

## Project Structure Quick Reference

```
lumbar-spine-classifier/
├── src/
│   ├── config.py          ← Modify here for settings
│   ├── train.py           ← Run training
│   ├── inference.py       ← Single prediction
│   ├── app.py             ← Streamlit app
│   ├── model.py           ← Model architecture
│   └── dataset.py         ← Data loading
├── data/                  ← Place images & labels here
├── outputs/               ← Models saved here
├── examples.py            ← Run examples
└── README.md              ← Full documentation
```

## Support & Docs

- 📖 **Full Docs**: See [README.md](README.md)
- 🔬 **Examples**: `python examples.py`
- 📝 **Config**: Edit `src/config.py`
- 🐛 **Issues**: Check troubleshooting section above

---

**Happy training! 🧠** 

*If you found this helpful, consider starring the repo ⭐*
