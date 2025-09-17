# Brain Tumor Classification (VGG16 · ResNet50 · InceptionV3)

End-to-end pipeline to classify **brain MRI slices** into **Tumor** vs **No Tumor** using three CNN backbones:
**VGG16 (224×224)**, **ResNet50 (224×224)**, and **InceptionV3 (299×299)**.

> This repository excludes heavy datasets and model checkpoints by design. See the **Data** and **Model Weights** sections below for download/placement instructions.

\1\n### InceptionV3 (299×299)
**Val:** loss 0.4092 · acc **0.815** · ROC‑AUC 0.896  
**Test:** loss 0.4146 · acc **0.809** · ROC‑AUC 0.891  
Confusion matrix (test): [[5564, 625], [476, 4587]]  
Precision/Recall/F1 (test): class 0 — 0.84/0.81/0.82 · class 1 — 0.78/0.81/0.79

### ResNet50 (224×224)
**Val:** loss 0.3833 · acc **0.825** · ROC‑AUC 0.907  
**Test:** loss 0.3895 · acc **0.819** · ROC‑AUC 0.903  
Confusion matrix (test): [[5039, 1152], [885, 4179]]  
Precision/Recall/F1 (test): class 0 — 0.85/0.81/0.83 · class 1 — 0.78/0.83/0.80

### VGG16 (224×224)
**Val:** loss 0.2284 · acc **0.900** · ROC‑AUC 0.97  
**Test:** loss 0.2419 · acc **0.900**  
Confusion matrix (test): [[5512, 679], [485, 4579]]

> Dataset split counts (images): Train 52,513 (No_Tumor 28,885 · Tumor 23,628) · Val 11,252 (6,189 / 5,063) · Test 11,255 (6,191 / 5,064).


---

## Project layout
```
.
├─ notebooks/                 # canonical notebooks for each model
├─ src/                       # (optional) utility code
├─ results/
│  ├─ metrics/                # CSV/JSON metrics
│  └─ figures/
│     ├─ overall/             # overview figures across models
│     ├─ inceptionv3/
│     ├─ resnet50/
│     └─ vgg16/
├─ models/
│  └─ checkpoints/            # (place model .pt files here locally; not in Git)
├─ data/
│  ├─ sample_data/            # small sample to sanity-check pipeline
│  └─ README_DATA.md          # where to get full datasets and how to place them
├─ scripts/                   # helper scripts (optional)
├─ .gitignore
├─ requirements.txt
└─ README.md
```

## How to run (quickstart)
```bash
# 1) Create environment
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Download datasets and place them as described in data/README_DATA.md
#    (You can also run notebooks against data/sample_data/ for a quick smoke test.)

# 3) (Optional) Place model weights under models/checkpoints/ (see Model Weights below)
# 4) Open notebooks in notebooks/ and run the evaluation cells
```

## Compute & Storage (Colab / GCS)
For large datasets and long training runs:
- **Google Colab (Pro recommended):** T4/A100 GPUs, higher VRAM, fewer disconnects. Use notebooks in `notebooks/` directly.
- **Google Cloud Storage (GCS):** Store datasets and model outputs reliably; access from Colab via `google-cloud-storage` or `gcsfs`.

**Colab quick setup**
```python
# In a Colab cell
!pip install -q -U gdown google-cloud-storage gcsfs fsspec pyarrow
from google.colab import userdata  # optional: manage secrets
```

**GCS quick setup**
```bash
pip install -U google-cloud-storage gcsfs fsspec pyarrow
gcloud auth application-default login   # or use service account in Colab
# Python example
from google.cloud import storage
client = storage.Client()
bucket = client.bucket("YOUR_BUCKET")
# read with gcsfs (pandas / pyarrow)
import pandas as pd
df = pd.read_parquet("gs://YOUR_BUCKET/path/to/file.parquet")
```

**Where to put data (not in Git):**
- Datasets (PNG/NPY/TFRecords) → GCS bucket (link them in `data/README_DATA.md`)
- Model checkpoints → GitHub Releases or GCS
- Large logs (CSV/Parquet) → GCS

## Data
Full datasets are hosted on **Google Drive** (not in Git). Download and extract into:

```
data/brain_tumor_images_224/
data/brain_tumor_images_299/
```

See **data/README_DATA.md** for the download links:
- 224×224: [[ADD_224_DRIVE_LINK_HERE]]
- 299×299: [[ADD_299_DRIVE_LINK_HERE]]

A tiny `data/sample_data/` is included for quick sanity checks.

## Model Weights
Model checkpoints are **not committed**. Either download via a GitHub Release or place them locally:

```
models/checkpoints/vgg16_updated_vgg16_224x224.pt
models/checkpoints/best_resnet50_224x224_epoch25.pt
models/checkpoints/best_inceptionv3_299x299_epoch25.pt
```

> If you publish a GitHub Release, add the assets above and link it here: [[ADD_WEIGHTS_RELEASE_LINK_HERE]].

## Notes
- Input normalization for 224×224 models uses ImageNet stats: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- Train/Val/Test split ≈ **70/15/15** (see `results/figures/overall/figure_03_split_counts.png`).
- Early stopping used to avoid overfitting.
- See `docs/methodology.md` for details on preprocessing & training configs.

---

## Acknowledgements
- PyTorch & Torchvision
- scikit-learn
- Colab (for training runs)


**Contact:** Suresh Chaudhary — cchaudhary.sc@gmail.com


---
**Data hosting**: Large datasets and artifacts are kept **outside Git**. Provide Drive/GCS links in `data/README_DATA.md` (e.g., `gs://your-bucket/...`).
