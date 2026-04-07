# Data Directory

This directory should contain your MRI images and corresponding labels.

## Data Format

### Image Files
Place your MRI scan images here. Supported formats:
- **.jpg / .jpeg** - JPEG images
- **.png** - PNG images
- **.dcm** - DICOM files (medical imaging standard)
- **.nii / .nii.gz** - NIfTI format (neuroimaging standard)

### Labels CSV File
Create a CSV file with image paths and severity labels:

```csv
image_path,left_nfn,right_nfn,left_sts,right_sts,scs
images/patient_001.jpg,0,0,1,0,0
images/patient_002.jpg,1,2,0,1,1
images/patient_003.jpg,2,2,2,2,2
```

**Columns:**
- `image_path` - Relative or absolute path to image file
- `left_nfn` - Left Neural Foraminal Narrowing severity
- `right_nfn` - Right Neural Foraminal Narrowing severity
- `left_sts` - Left Subarticular Stenosis severity
- `right_sts` - Right Subarticular Stenosis severity
- `scs` - Spinal Canal Stenosis severity

**Severity Levels:**
- `0` - Normal/Mild
- `1` - Moderate
- `2` - Severe

## Directory Structure Example

```
data/
├── README.md              # This file
├── sample_labels.csv      # Example labels
├── patient_001.jpg
├── patient_002.jpg
├── patient_003.jpg
├── sagittal/
│   ├── patient_004_sag_T1.jpg
│   ├── patient_005_sag_T2.jpg
│   └── ...
└── axial/
    ├── patient_006_ax_T2.jpg
    ├── patient_007_ax_T2.jpg
    └── ...
```

## Data Requirements

### Recommended
- **Minimum samples**: 100+ images total
- **Class balance**: Try to balance across severity levels
- **Image quality**: High-resolution, clear MRI scans
- **Image size**: Any size (will be resized to 224×224)
- **Format**: T2-weighted or comparable for consistency

### Optional
- Multiple views (sagittal, axial, coronal)
- Multiple sequences (T1, T2, STIR)
- Patient metadata (age, gender)

## Preparing Your Data

### Step 1: Organize Images
Group your MRI images in this directory with a consistent naming scheme:
```
patient_001.jpg
patient_002.jpg
patient_003.jpg
```

### Step 2: Generate Labels
Create a CSV with labels for each image. You can:
- Manually annotate based on clinical reports
- Use semi-automated labeling
- Import from existing PACS/clinical databases

### Step 3: Verify Data
- Check CSV format is correct (comma-separated)
- Verify all image paths exist
- Ensure severity values are 0, 1, or 2
- Check for missing or invalid entries

### Step 4: Split Data
The training script automatically splits into train/validation/test:
- Train: 80% of data
- Validation: 10% of data
- Test: 10% of data

## Example: Creating Labels CSV Programmatically

```python
import pandas as pd
import os

# List all images
image_dir = "data/"
images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.dcm'))]

# Create dataframe
data = []
for img in sorted(images):
    # You would assign labels based on clinical data
    # This is just a placeholder
    labels = {
        'image_path': img,
        'left_nfn': 0,      # Replace with actual labels
        'right_nfn': 1,
        'left_sts': 0,
        'right_sts': 1,
        'scs': 0
    }
    data.append(labels)

# Save to CSV
df = pd.DataFrame(data)
df.to_csv('data/labels.csv', index=False)
```

## Privacy & HIPAA Compliance

When using real patient data:
- ✅ Remove all PHI (Protected Health Information)
- ✅ De-identify images (remove patient names, IDs, dates)
- ✅ Use anonymized patient codes (e.g., "patient_001")
- ✅ Get IRB approval for research
- ✅ Ensure HIPAA compliance
- ✅ Use secure storage

## Data Statistics

After preparing your data, check statistics:

```python
from src.dataset import LumbarSpineDataset

dataset = LumbarSpineDataset("data/labels.csv", "data/")
print(f"Total samples: {len(dataset)}")

dist = dataset.get_class_distribution()
for condition, classes in dist.items():
    print(f"{condition}:")
    for severity, count in classes.items():
        print(f"  {severity}: {count}")
```

## Common Issues

### Issue: "Image not found"
- ✓ Verify paths in CSV are correct (relative to image_dir)
- ✓ Check image files exist and are readable
- ✓ Ensure no typos in filenames

### Issue: "Invalid label values"
- ✓ Ensure labels are 0, 1, or 2 only
- ✓ Check for missing values (NaN)
- ✓ Verify CSV parsing (delimiter should be comma)

### Issue: "Severe class imbalance"
- ✓ Oversample minority classes
- ✓ Use weighted loss (enabled by default)
- ✓ Collect more data for underrepresented classes

## References

- Sample labels: `sample_labels.csv`
- Dataset docs: See `src/dataset.py`
- Training guide: See main `README.md`

---

For questions about data preparation, see the main README or open an issue on GitHub.
