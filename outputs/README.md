# Outputs Directory

This directory stores training outputs including models, checkpoints, and logs.

## Structure

```
outputs/
├── models/          # Saved model checkpoints
│   ├── best_model.pt
│   ├── last_model.pt
│   └── scaler.pt
└── logs/            # Training logs and metrics
    ├── training_history.json
    └── training_history.png
```

## Files Generated During Training

### Models Directory
- **best_model.pt**: Best model checkpoint (lowest validation loss)
- **last_model.pt**: Last epoch model checkpoint
- **scaler.pt**: Feature normalization scaler (if used)

### Logs Directory
- **training_history.json**: Metrics per epoch (loss, F1, accuracy, etc.)
- **training_history.png**: Visualization of loss and metrics curves

## Not Tracked
These files are NOT tracked in git (see .gitignore):
- `*.pt`, `*.pth` - Model files
- `*.json`, `*.png` - Log files

This keeps the repository lightweight and doesn't bloat git with large binary files.

## Resuming Training
To resume training from a checkpoint:

```bash
python src/train.py \
    --csv data/labels.csv \
    --image-dir data/ \
    --resume outputs/models/last_model.pt
```

## Inference
To use a trained model for predictions:

```python
from src.inference import Predictor

predictor = Predictor(model_path="outputs/models/best_model.pt")
results = predictor.predict_image("test_image.jpg")
```

---

This directory is auto-created during training. See main README for training instructions.
