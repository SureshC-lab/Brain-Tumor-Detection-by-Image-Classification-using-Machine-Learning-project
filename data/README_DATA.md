# Datasets (kept out of Git)

This project uses two prepared image splits:

Initially the dataset was downloaded from this link:
https://drive.google.com/drive/folders/1HqEgzS8BV2c7xYNrZdEAnrHk7osJJ--2

>Later this dataset is classified, normalized and converted in to 224*224 and 299*299 dataset and again stored inside drive as below.
> The full datasets are NOT stored in Git. Download from Google Drive and extract
> into the `data/` folder paths above.

## 🔗 Download links (add yours here)

- 224×224 ZIP (Google Drive): [https://drive.google.com/file/d/1E2dliQUaPJRXr2RLH2v0mx6irKfKZbzL/view?usp=sharing]
- 299×299 ZIP (Google Drive): [https://drive.google.com/file/d/1zNfILtwA3Utrcmo9e8uGhlcUfQBFnxMe/view?usp=sharing]

- 
> Tip: set Drive sharing to **Anyone with the link – Viewer** (or share directly with your interviewer).

## ⬇️ Quick setup
**Linux/Mac:**
```bash
mkdir -p data
unzip brain_tumor_images_224.zip -d data/
unzip brain_tumor_images_299.zip -d data/
```

**Windows:**
Right-click each zip → **Extract All…** into the `data\` folder.

## 📂 Expected structure
```
data/
  brain_tumor_images_224/
    train/No_Tumor/*.png
    train/Tumor/*.png
    val/No_Tumor/*.png
    val/Tumor/*.png
    test/No_Tumor/*.png
    test/Tumor/*.png
  brain_tumor_images_299/
    train/...
    val/...
    test/...
```

## (Optional) Colab with gdown
```python
!pip -q install gdown
FILE_ID_224 = "REPLACE_WITH_224_FILE_ID"
FILE_ID_299 = "REPLACE_WITH_299_FILE_ID"
!gdown --id $FILE_ID_224 -O brain_tumor_images_224.zip
!gdown --id $FILE_ID_299 -O brain_tumor_images_299.zip
!mkdir -p data && unzip -q brain_tumor_images_224.zip -d data/ && unzip -q brain_tumor_images_299.zip -d data/
```
