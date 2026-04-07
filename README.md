# Lumbar Spine Classification

**Multi-class deep learning model** for automated classification of lumbar spine degenerative conditions from MRI images.

## Problem

Lumbar spine degenerative changes cause neurological symptoms and disability. This project automates classification of 5 spine conditions at 3 severity levels each (15 classes total).

### Classification Task

| Condition | Severity Levels |
|-----------|-----------------|
| 1. Left Neural Foraminal Narrowing | Normal/Mild, Moderate, Severe |
| 2. Right Neural Foraminal Narrowing | Normal/Mild, Moderate, Severe |
| 3. Left Subarticular Stenosis | Normal/Mild, Moderate, Severe |
| 4. Right Subarticular Stenosis | Normal/Mild, Moderate, Severe |
| 5. Spinal Canal Stenosis | Normal/Mild, Moderate, Severe |

**Output:** 15 classes (5 conditions × 3 severity levels)

## Model

- **Backbone:** EfficientNet-B3 (8.2M parameters, pretrained ImageNet)
- **Task:** 15-class single-label classification
- **Loss:** Cross-Entropy Loss
- **Optimizer:** Adam

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare data
# Create CSV with format:
#   image_path,condition_id,severity_id
# Example:
#   image1.jpg,0,0
#   image2.jpg,1,2

# Place CSV and images in data/ directory
```

## Usage

### Training

```bash
python src/train.py \
    --csv data/labels.csv \
    --image-dir data/ \
    --epochs 50 \
    --batch-size 32 \
    --lr 1e-3
```

**Output:** `outputs/best_model.pth`

### Inference

```bash
python src/inference.py \
    --image path/to/image.jpg \
    --model outputs/best_model.pth
```

**Output:**
```
Condition: Left Neural Foraminal Narrowing
Severity:  Moderate
Confidence: 94.32%
```

## Project Structure

```
lumbar-spine-classifier/
├── src/
│   ├── config.py          # Configuration (paths, hyperparameters)
│   ├── dataset.py         # Dataset loading and preprocessing
│   ├── model.py           # EfficientNet model (15 classes)
│   ├── train.py           # Training loop
│   ├── inference.py       # Single image prediction
│   ├── utils.py           # Utility functions
│   └── __init__.py
├── data/
│   ├── labels.csv         # Image paths and labels
│   └── *.jpg              # MRI images
├── outputs/
│   └── best_model.pth     # Trained model (after training)
├── requirements.txt       # Dependencies
├── README.md              # This file
├── LICENSE                # MIT License
└── .gitignore
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (optional, for GPU acceleration)

See `requirements.txt` for full dependencies.

## Default Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch Size | 32 |
| Learning Rate | 1e-3 |
| Max Epochs | 50 |
| Early Stopping Patience | 10 |
| Image Size | 224×224 |
| Train/Val/Test Split | 70/20/10 |

## Data Format

**CSV Format:**
```
image_path,condition_id,severity_id
mri_001.jpg,0,0
mri_002.jpg,1,2
mri_003.jpg,2,1
```

**Condition IDs:** 0-4 (5 conditions)
**Severity IDs:** 0-2 (Normal/Mild, Moderate, Severe)

## Performance

Model predicts class = `condition_id * 3 + severity_id`
- Class 0-2: Condition 0 (Left NFN) - Severities 0-2
- Class 3-5: Condition 1 (Right NFN) - Severities 0-2
- ...
- Class 12-14: Condition 4 (Spinal Canal Stenosis) - Severities 0-2

## License

MIT License. See [LICENSE](LICENSE) for details.

## Citation

If you use this project, please cite:
```
@software{lumbar_spine_classifier,
  title={Lumbar Spine Classification},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/lumbar-spine-classifier}
}
```
