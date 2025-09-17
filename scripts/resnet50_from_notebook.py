# Converted from resnet50_updated (1).ipynb on 2025-09-12T10:41:40.896875Z
# NOTE: This is a direct export of notebook code cells in order.
# Any Jupyter/Colab magics are preserved as comments if found.


# %% Cell 1
from google.colab import auth
from google.cloud import storage
import zipfile
import os

auth.authenticate_user()

bucket_name = "brain_tumor_dataset_resnet50"
blob_name = "final_augmented_train_data_224x224.zip"
zip_path = "/content/final_augmented_train_data_224x224.zip"
extract_path = "/content/augmented_train_data_224x224"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(blob_name)
blob.download_to_filename(zip_path)
print(" Downloaded dataset zip from GCS")

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
print("✅ Extracted dataset to:", extract_path)

print("📂 Classes:", os.listdir(extract_path))


# %% Cell 2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

#  Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 1
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

#  Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#  Paths
train_dir = "/content/augmented_train_data_224x224"

#  Image transform for ResNet50
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

#  Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

#  Load pretrained ResNet50 and update FC layer
model = models.resnet50(pretrained=True)
for param in model.parameters():
    param.requires_grad = False  # Freeze feature extractor

model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(device)

#  Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting training with early stopping (no saving yet)...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    #  Early Stopping Logic (no saving)
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print(" Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print(f"\n🏁 Training complete. You can now save the model manually using:")


# %% Cell 3
import torch
from torchvision import models

# ✅ Assuming your trained model is in `model` variable
# If model not in memory, reload architecture before saving:
from torchvision.models import ResNet50_Weights
model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)

# ✅ Assuming it has already been trained — now move to CPU before saving
model = model.cpu()  # Optional if you're on GPU

# ✅ Save model to /content
save_path = "/content/best_version_resnet50_224x224_epoch1.pt"
torch.save(model.state_dict(), save_path)

print(f"✅ Model saved to: {save_path}")


# %% Cell 4
from google.colab import auth
from google.cloud import storage
import zipfile
import os

#Validation Loss & Accuracy
bucket_name = "brain_tumor_dataset_resnet50"
zip_filename = "final_splited_classified_data.zip"
local_zip_path = "/content/final_splitted_classified_data.zip"
extract_dir = "/content/final_split_data"

# Download from GCS
client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(zip_filename)
blob.download_to_filename(local_zip_path)

# Extract
with zipfile.ZipFile(local_zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print("✅ Test dataset extracted to:", extract_dir)


# %% Cell 5
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch1.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 6
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Configs
BATCH_SIZE = 32
NUM_EPOCHS = 3  # Epochs 2, 3, 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch1.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch4.pt"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load training data
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load model from checkpoint
model = models.resnet50(weights=None)  # No reloading weights
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop from epoch 2 to 4
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Continuing training from epoch 2 to 4...\n")

for epoch in range(2, 5):  # Epoch 2, 3, 4
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch}/4 | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch} due to no improvement in loss.")
        break

# ✅ Save new model (epoch 4)
torch.save(model.state_dict(), new_model_path)
print(f"💾 Model saved to: {new_model_path}")


# %% Cell 7
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch4.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 8
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 6  # 5 to 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch4.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch10.pt"

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image Transform (224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load model from Epoch 4 checkpoint
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop from Epoch 5 to 10
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Continuing ResNet50 training from epoch 5 to 10 with early stopping...\n")

for epoch in range(5, 11):  # Epochs 5 to 10
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    # ✅ Early Stopping
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected, updating best loss.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}.")
        break

# ✅ Save model after training ends
torch.save(model.state_dict(), new_model_path)
print(f"💾 Model saved to: {new_model_path}")


# %% Cell 9
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch10.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 10
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 3  # Epochs 11 to 13
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch10.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch13.pt"

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image Transform (224x224 for ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load ResNet50 from checkpoint at epoch 10
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training from Epoch 11 to 13
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Continuing ResNet50 training from Epoch 11 to 13...\n")

for epoch in range(11, 14):  # Epochs 11, 12, 13
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    # ✅ Early Stopping
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected, best loss updated.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}")
        break

# ✅ Save model
torch.save(model.state_dict(), new_model_path)
print(f"💾 Model saved to: {new_model_path}")


# %% Cell 11
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch13.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 12
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 3  # Epochs 14 to 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch13.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch16.pt"

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transform (224x224 for ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load ResNet50 from checkpoint at epoch 13
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop from epoch 14 to 16
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Resuming ResNet50 training: Epochs 14–16...\n")

for epoch in range(14, 17):  # Epochs 14 to 16
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    # ✅ Early Stopping
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}")
        break

# ✅ Save trained model
torch.save(model.state_dict(), new_model_path)
print(f"💾 Model saved to: {new_model_path}")


# %% Cell 13
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch16.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 14
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 2  # Epochs 17–18 only
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch16.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch18.pt"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transforms for ResNet50 (224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset & DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load ResNet50 and checkpoint
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop: Epochs 17 to 18
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Resuming ResNet50 training: Epochs 17–18...\n")

for epoch in range(17, 19):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}")
        break

# ✅ Save model
torch.save(model.state_dict(), new_model_path)
print(f"\n💾 Final model saved to: {new_model_path}")


# %% Cell 15
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch18.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 16
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 2  # Epochs 19–20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch18.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch20.pt"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load ResNet50 from checkpoint
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop: Epochs 19 to 20
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Continuing ResNet50 training: Epochs 19–20...\n")

for epoch in range(19, 21):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}")
        break

# ✅ Save updated model
torch.save(model.state_dict(), new_model_path)
print(f"\n💾 Final model saved to: {new_model_path}")


# %% Cell 17
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch20.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 18
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 2  # Epochs 21–22
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch20.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch22.pt"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transforms (224x224 for ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load ResNet50 from previous checkpoint
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training Loop: Epochs 21 to 22
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Resuming ResNet50 training: Epochs 21–22...\n")

for epoch in range(21, 23):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}")
        break

# ✅ Save the updated model
torch.save(model.state_dict(), new_model_path)
print(f"\n💾 Model saved to: {new_model_path}")


# %% Cell 19
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch22.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 20
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 2  # Epochs 23–24
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch22.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch24.pt"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load ResNet50 from checkpoint
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training Loop: Epochs 23 to 24
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Resuming ResNet50 training: Epochs 23–24...\n")

for epoch in range(23, 25):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}")
        break

# ✅ Save updated model
torch.save(model.state_dict(), new_model_path)
print(f"\n💾 Final model saved to: {new_model_path}")


# %% Cell 21
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch24.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 22
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 1  # Epoch 25 only
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"
checkpoint_path = "/content/best_version_resnet50_224x224_epoch24.pt"
new_model_path = "/content/best_version_resnet50_224x224_epoch25.pt"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load dataset
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load ResNet50 model from previous checkpoint
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training Loop for Epoch 25
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Training ResNet50: Epoch 25\n")

for epoch in range(25, 26):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping triggered at epoch {epoch}")
        break

# ✅ Save final model
torch.save(model.state_dict(), new_model_path)
print(f"\n💾 Model after Epoch 25 saved to: {new_model_path}")


# %% Cell 23
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# ✅ Paths
val_dir = "/content/final_split_data/val"
model_path = "/content/best_version_resnet50_224x224_epoch25.pt"

# ✅ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (for ResNet50 - 224x224)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load model architecture and weights
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Loss function
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 24
from google.colab import auth
from google.cloud import storage
import os

# ✅ Authenticate
auth.authenticate_user()

# ✅ Setup Google Cloud Storage
bucket_name = "brain_tumor_dataset_resnet50"
folder_name = "resnet50.models"
local_model_dir = "/content"
client = storage.Client()
bucket = client.bucket(bucket_name)

# ✅ Loop through and upload all ResNet50 model checkpoints (Epoch 1 to 25)
for epoch in range(1, 26):
    filename = f"best_version_resnet50_224x224_epoch{epoch}.pt"
    local_path = os.path.join(local_model_dir, filename)
    blob_path = f"{folder_name}/{filename}"

    if os.path.exists(local_path):
        blob = bucket.blob(blob_path)
        blob.upload_from_filename(local_path)
        print(f"✅ Uploaded: {filename} to gs://{bucket_name}/{blob_path}")
    else:
        print(f"❌ File not found: {filename}")


# %% Cell 25
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch1.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 1)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 26
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch4.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 4)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 27
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch10.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 10)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 28
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch13.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 13)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 29
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch16.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 16)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 30
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch18.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 18")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 31
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch20.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 20)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 32
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch22.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 22)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 33
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch24.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 24)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 34
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/best_version_resnet50_224x224_epoch25.pt"
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Evaluation Function
def evaluate_model(loader, label):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    # ✅ Print Results
    print(f"\n📊 {label} Results (Epoch 25)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Run Both Evaluations
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 35
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np


# %% Cell 36
def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    labels = ['No Tumor', 'Tumor']

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(title)
    plt.tight_layout()
    plt.show()


# %% Cell 37
y_true_vgg, y_pred_vgg = [...]   # actual and predicted labels for VGG16
y_true_resnet, y_pred_resnet = [...]   # for ResNet50
y_true_incep, y_pred_incep = [...]     # for InceptionV3


# %% Cell 38
# Step 1: Install required libraries if not already
# !pip install --upgrade google-cloud-storage openpyxl

# Step 2: Authenticate and access Google Cloud Storage
from google.colab import auth
from google.cloud import storage
auth.authenticate_user()

# Step 3: Download Excel file from GCS
bucket_name = "brain_tumor_dataset_resnet50"
blob_path = "overall output/final output Performances.xlsx"
local_file_path = "/content/Final_Ouput_Performances.xlsx"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(blob_path)
blob.download_to_filename(local_file_path)
print(f"✅ Downloaded file from GCS to {local_file_path}")


# %% Cell 39
# ✅ Step 1: Authenticate and download file from GCS
from google.colab import auth
from google.cloud import storage
import pandas as pd

auth.authenticate_user()

bucket_name = "brain_tumor_dataset_resnet50"
blob_path = "/final_output_performances.xlsx"
local_path = "/content/final_output_performance.xlsx"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(blob_path)
blob.download_to_filename(local_path)

print("✅ File downloaded from GCS successfully.")


# %% Cell 40
# Step 1: Setup
from google.colab import auth
from google.cloud import storage
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Authenticate
auth.authenticate_user()

# Step 2: Access and Download Excel from GCS
bucket_name = "brain_tumor_dataset_resnet50"
blob_path = "final_output_performances.xlsx"
local_path = "/content/final_output_performances.xlsx"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(blob_path)
blob.download_to_filename(local_path)
print("✅ File downloaded from GCS")

# Step 3: Load all sheets
xls = pd.ExcelFile(local_path)
for sheet in xls.sheet_names:
    df = pd.read_excel(xls, sheet_name=sheet, index_col=0)

    # Ensure 2x2 matrix
    if df.shape == (2, 2):
        plt.figure(figsize=(4, 3))
        sns.heatmap(df, annot=True, fmt='d', cmap="Blues", cbar=False)
        plt.title(f"{sheet} Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.show()
    else:
        print(f"❌ Skipped: '{sheet}' is not a 2x2 confusion matrix.")


# %% Cell 41
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 📊 Define 2x2 confusion matrices for each model (Test Results)

# VGG16
vgg16_cm = np.array([[5512, 679],
                     [485, 4579]])

# ResNet50
resnet50_cm = np.array([[5039, 1152],
                        [885, 4179]])

# InceptionV3
inceptionv3_cm = np.array([[5564, 625],
                           [476, 4587]])

# 📍 Dictionary of matrices for looping
conf_matrices = {
    "VGG16": vgg16_cm,
    "ResNet50": resnet50_cm,
    "InceptionV3": inceptionv3_cm
}

# 📈 Plot Heatmaps
for model_name, cm in conf_matrices.items():
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f"{model_name} Confusion Matrix (Test)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks([0.5, 1.5], ["No Tumor", "Tumor"])
    plt.yticks([0.5, 1.5], ["No Tumor", "Tumor"], rotation=0)
    plt.tight_layout()
    plt.show()
