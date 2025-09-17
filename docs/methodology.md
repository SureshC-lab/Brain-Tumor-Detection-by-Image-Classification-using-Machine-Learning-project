# Methodology

## Data & Preprocessing
- Input sizes: **224×224** (VGG16/ResNet50), **299×299** (InceptionV3)
- Normalization (224×224 models): mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- Split strategy: ~**70/15/15** Train/Val/Test (see figures in `results/figures/overall/`)
- Augmentation: flips/brightness/other standard transforms (see notebooks for exact ops)

## Training
- Optimizer/criterion: as configured per notebook (see `notebooks/`)
- Early stopping used to prevent overfitting
- Checkpointing: best-val model saved per backbone

## Evaluation
- Metrics: Accuracy, per-class Precision/Recall/F1, ROC-AUC
- Confusion matrices per test split
- See `results/metrics/` (CSV/JSON) and `results/figures/` (screenshots) for details
