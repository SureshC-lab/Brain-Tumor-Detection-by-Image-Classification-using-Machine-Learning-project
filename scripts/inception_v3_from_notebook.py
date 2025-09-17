# Converted from Inception_V3.ipynb on 2025-09-12T10:41:40.887156Z
# NOTE: This is a direct export of notebook code cells in order.
# Any Jupyter/Colab magics are preserved as comments if found.


# %% Cell 1
import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage

#  Authenticate Google Cloud
auth.authenticate_user()

#  Download and extract dataset from GCS
bucket_name = "brain_tumor_dataset_resnet50"
gcs_path = "inceptionv3/final_augmented_299x299.zip"
local_zip_path = "/content/final_augmented_299x299.zip"
extract_path = "/content/augmented_train_data_299x299"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(gcs_path)
blob.download_to_filename(local_zip_path)
print(f"\n Downloaded dataset to {local_zip_path}")

with zipfile.ZipFile(local_zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print(f" Extracted dataset to {extract_path}")

#  Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 1
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

#  Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#  Transform for InceptionV3 (299x299)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

#  Dataset and Dataloader
train_dataset = datasets.ImageFolder(extract_path, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

#  Load pretrained InceptionV3 with correct aux_logits setting
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
for param in model.parameters():
    param.requires_grad = False

#  Replace FC layer
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(device)

#  Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

#  Training with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("\n Starting InceptionV3 training (monitoring only)...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]  # Handle aux_logits=True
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

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 training complete. You can now choose to save the model manually if satisfied.")


# %% Cell 2
import os
import zipfile
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage

# ✅ Authenticate GCS
auth.authenticate_user()

# ✅ Download validation zip from GCS
bucket_name = "brain_tumor_dataset_resnet50"
val_zip_blob = "brain_tumor_classified_pngs.zip"
val_zip_path = "/content/brain_tumor_classified_pngs.zip"
val_extract_path = "/content/val_data_299x299"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(val_zip_blob)
blob.download_to_filename(val_zip_path)
print(f"✅ Downloaded validation zip to {val_zip_path}")

# ✅ Extract zip
with zipfile.ZipFile(val_zip_path, 'r') as zip_ref:
    zip_ref.extractall(val_extract_path)
print(f"✅ Extracted to {val_extract_path}")

# ✅ Transform (for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_extract_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Device and criterion
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
model.eval()
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # InceptionV3 returns (main, aux)
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final results
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 3
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transformation (299x299 for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load dataset from already extracted path
train_dir = "/content/augmented_train_data_299x299"
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained InceptionV3
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
for param in model.parameters():
    param.requires_grad = False

# ✅ Replace final fully connected layer
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting InceptionV3 training...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # aux_logits returns (main, aux)
            outputs = outputs[0]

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

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 training complete. Save the model if satisfied.")


# %% Cell 4
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (used during training)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset (already extracted)
val_path = "/content/val_data_299x299"
val_dataset = datasets.ImageFolder(val_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Define criterion (loss function)
criterion = nn.CrossEntropyLoss()

# ✅ Evaluate validation performance
model.eval()
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # Handle InceptionV3 aux_logits
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Results
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 5
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 3
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transformation (299x299 for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load dataset from already extracted path
train_dir = "/content/augmented_train_data_299x299"
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained InceptionV3
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
for param in model.parameters():
    param.requires_grad = False

# ✅ Replace final fully connected layer
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting InceptionV3 training...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # aux_logits returns (main, aux)
            outputs = outputs[0]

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

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 training complete. Save the model if satisfied.")


# %% Cell 6
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (used during training)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset (already extracted)
val_path = "/content/val_data_299x299"
val_dataset = datasets.ImageFolder(val_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Define criterion (loss function)
criterion = nn.CrossEntropyLoss()

# ✅ Evaluate validation performance
model.eval()
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # Handle InceptionV3 aux_logits
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Results
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 7
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transformation (299x299 for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load dataset from already extracted path
train_dir = "/content/augmented_train_data_299x299"
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained InceptionV3
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
for param in model.parameters():
    param.requires_grad = False

# ✅ Replace final fully connected layer
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting InceptionV3 training...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # aux_logits returns (main, aux)
            outputs = outputs[0]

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

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 training complete. Save the model if satisfied.")


# %% Cell 8
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (used during training)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset (already extracted)
val_path = "/content/val_data_299x299"
val_dataset = datasets.ImageFolder(val_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Define criterion (loss function)
criterion = nn.CrossEntropyLoss()

# ✅ Evaluate validation performance
model.eval()
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # Handle InceptionV3 aux_logits
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Results
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 9
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 6
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transformation (299x299 for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load dataset from already extracted path
train_dir = "/content/augmented_train_data_299x299"
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained InceptionV3
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
for param in model.parameters():
    param.requires_grad = False

# ✅ Replace final fully connected layer
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting InceptionV3 training...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # aux_logits returns (main, aux)
            outputs = outputs[0]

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

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 training complete. Save the model if satisfied.")


# %% Cell 10
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (used during training)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset (already extracted)
val_path = "/content/val_data_299x299"
val_dataset = datasets.ImageFolder(val_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Define criterion (loss function)
criterion = nn.CrossEntropyLoss()

# ✅ Evaluate validation performance
model.eval()
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # Handle InceptionV3 aux_logits
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Results
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 11
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image transformation (299x299 for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load dataset from already extracted path
train_dir = "/content/augmented_train_data_299x299"
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained InceptionV3
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
for param in model.parameters():
    param.requires_grad = False

# ✅ Replace final fully connected layer
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting InceptionV3 training...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # aux_logits returns (main, aux)
            outputs = outputs[0]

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

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 training complete. Save the model if satisfied.")


# %% Cell 12
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (used during training)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset (already extracted)
val_path = "/content/val_data_299x299"
val_dataset = datasets.ImageFolder(val_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Define criterion (loss function)
criterion = nn.CrossEntropyLoss()

# ✅ Evaluate validation performance
model.eval()
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # Handle InceptionV3 aux_logits
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Results
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 13
import torch
from google.colab import auth
from google.cloud import storage

# ✅ Step 1: Save the model locally in content
model_save_path = "/content/best_inceptionv3_299x299.pt"
torch.save(model.state_dict(), model_save_path)
print(f"✅ Model saved locally at: {model_save_path}")

# ✅ Step 2: Authenticate and Upload to GCS
auth.authenticate_user()

bucket_name = "brain_tumor_dataset_resnet50"
destination_blob_path = "inceptionv3/best_inceptionv3_299x299.pt"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(destination_blob_path)
blob.upload_from_filename(model_save_path)

print(f"✅ Uploaded to GCS: gs://{bucket_name}/{destination_blob_path}")


# %% Cell 14
import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage

# ✅ Authenticate Google Cloud
auth.authenticate_user()

# ✅ Google Cloud Setup
bucket_name = "brain_tumor_dataset_resnet50"
dataset_zip_blob = "inceptionv3/final_augmented_299x299.zip"
model_blob = "inceptionv3/best_inceptionv3_299x299.pt"
local_dataset_zip = "/content/final_augmented_299x299.zip"
local_model_path = "/content/best_inceptionv3_299x299.pt"
extract_dir = "/content/augmented_train_data_299x299"

# ✅ Initialize GCS client
client = storage.Client()
bucket = client.bucket(bucket_name)

# ✅ Download dataset ZIP
blob = bucket.blob(dataset_zip_blob)
blob.download_to_filename(local_dataset_zip)
print(f"✅ Downloaded dataset: {local_dataset_zip}")

# ✅ Extract dataset
with zipfile.ZipFile(local_dataset_zip, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)
print(f"✅ Extracted dataset to: {extract_dir}")

# ✅ Download trained model checkpoint
model_blob = bucket.blob(model_blob)
model_blob.download_to_filename(local_model_path)
print(f"✅ Downloaded model checkpoint to: {local_model_path}")

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 10  # Additional epochs
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image Transform (299x299 for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset & Dataloader
train_dataset = datasets.ImageFolder(extract_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load InceptionV3 model
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=None, aux_logits=True)  # no new weights
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)

# ✅ Load checkpoint weights
model.load_state_dict(torch.load(local_model_path, map_location=device))
print("✅ Loaded pretrained model from checkpoint!")

model = model.to(device)

# ✅ Define Loss & Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training Loop (resumed training)
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Resuming InceptionV3 training...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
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

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+1} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 continued training complete. Save if satisfied.")


# %% Cell 15
import os
import zipfile
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage

# ✅ Authenticate GCS
auth.authenticate_user()

# ✅ Download validation zip from GCS
bucket_name = "brain_tumor_dataset_resnet50"
val_zip_blob = "brain_tumor_classified_pngs.zip"
val_zip_path = "/content/brain_tumor_classified_pngs.zip"
val_extract_path = "/content/val_data_299x299"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(val_zip_blob)
blob.download_to_filename(val_zip_path)
print(f"✅ Downloaded validation zip to {val_zip_path}")

# ✅ Extract zip
with zipfile.ZipFile(val_zip_path, 'r') as zip_ref:
    zip_ref.extractall(val_extract_path)
print(f"✅ Extracted to {val_extract_path}")

# ✅ Transform (for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset
val_dataset = datasets.ImageFolder(val_extract_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Device and criterion
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

# ✅ Validation loop
model.eval()
val_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # InceptionV3 returns (main, aux)
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final results
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 16
torch.save(model.state_dict(), "/content/best_inceptionv3_299x299_epoch10.pt")


# %% Cell 17
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ✅ Paths (everything already in /content)
train_dir = "/content/augmented_train_data_299x299"
model_path = "/content/best_inceptionv3_299x299_epoch10.pt"

# ✅ Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 20  # Continue from epoch 11 to 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image Transform (InceptionV3 input size)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load model
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=None, aux_logits=True)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)

# ✅ Load trained weights from epoch 10
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
print("✅ Loaded model from: best_inceptionv3_299x299_epoch10.pt")

# ✅ Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Resume training
best_loss = float('inf')
epochs_no_improve = 0

print("\n🚀 Resuming InceptionV3 training from epoch 11...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):  # Handle aux_logits=True
            outputs = outputs[0]
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {epoch+11}/20 | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {epoch+11} due to no improvement in loss.")
        break

print("\n🏁 InceptionV3 continued training complete. Save the model if satisfied.")


# %% Cell 18
import torch
from google.colab import auth
from google.cloud import storage

# ✅ Step 1: Save the model locally in content
model_save_path = "/content/best_inceptionv3_299x299_epoch20.pt"
torch.save(model.state_dict(), model_save_path)
print(f"✅ Model saved locally at: {model_save_path}")

# ✅ Step 2: Authenticate and Upload to GCS
auth.authenticate_user()

bucket_name = "brain_tumor_dataset_resnet50"
destination_blob_path = "inceptionv3/best_inceptionv3_299x299_epoch20.pt"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(destination_blob_path)
blob.upload_from_filename(model_save_path)

print(f"✅ Uploaded to GCS: gs://{bucket_name}/{destination_blob_path}")


# %% Cell 19
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage

# ✅ Authenticate GCS
auth.authenticate_user()

# ✅ Settings
bucket_name = "brain_tumor_dataset_resnet50"
gcs_model_path = "inceptionv3/best_inceptionv3_299x299_epoch25.pt"
local_model_input_path = "/content/best_inceptionv3_299x299_epoch20.pt"
local_model_output_path = "/content/best_inceptionv3_299x299_epoch25.pt"
train_dir = "/content/augmented_train_data_299x299"

# ✅ Hyperparameters
START_EPOCH = 21
NUM_EPOCHS = 5  # ➡️ Epochs 21–25
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transforms for InceptionV3 (299x299)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load dataset
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load InceptionV3 model
from torchvision.models import Inception_V3_Weights
model = models.inception_v3(weights=None, aux_logits=True)
model.fc = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.fc.in_features, 2)
)

# ✅ Load previous checkpoint
model.load_state_dict(torch.load(local_model_input_path, map_location=device))
print(f"✅ Loaded model from: {local_model_input_path}")
model = model.to(device)

# ✅ Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training Loop
best_loss = float('inf')
epochs_no_improve = 0

print(f"\n🚀 Resuming InceptionV3 training from epoch {START_EPOCH}...\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    print(f"Epoch {START_EPOCH + epoch}/{START_EPOCH + NUM_EPOCHS - 1} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        epochs_no_improve = 0
        print("✅ Improvement detected.\n")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s)\n")

    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"🛑 Early stopping at epoch {START_EPOCH + epoch} due to no improvement.")
        break

# ✅ Save model to local path
torch.save(model.state_dict(), local_model_output_path)
print(f"💾 Model saved locally at: {local_model_output_path}")

# ✅ Upload to GCS
client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(gcs_model_path)
blob.upload_from_filename(local_model_output_path)
print(f"☁️ Model uploaded to GCS: gs://{bucket_name}/{gcs_model_path}")


# %% Cell 20
import os
import zipfile
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage

# ✅ Authenticate GCS
auth.authenticate_user()
client = storage.Client()
bucket = client.bucket("brain_tumor_dataset_resnet50")

# ✅ Download model
model_blob = "inceptionv3/best_inceptionv3_299x299_epoch25.pt"
model_local_path = "/content/best_inceptionv3_299x299_epoch25.pt"
bucket.blob(model_blob).download_to_filename(model_local_path)
print("✅ Downloaded model checkpoint.")

# ✅ Download dataset zip
zip_blob = "final_splited_classified_data.zip"
zip_local_path = "/content/final_splitted_classified_data.zip"
extract_path = "/content/final_data_split"
bucket.blob(zip_blob).download_to_filename(zip_local_path)
print("✅ Downloaded split dataset.")

# ✅ Extract zip
with zipfile.ZipFile(zip_local_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
print(f"✅ Extracted dataset to {extract_path}")

# ✅ Define data directories
val_dir = os.path.join(extract_path, "val")   # /val/Tumor, /val/No_Tumor
test_dir = os.path.join(extract_path, "test") # /test/Tumor, /test/No_Tumor

# ✅ Define transforms
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Load model
model = models.inception_v3(weights=None, aux_logits=True)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_local_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load validation data
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
print(f"✅ Validation dataset loaded with {len(val_dataset)} samples.")

# ✅ Validation Loss Evaluation
criterion = nn.CrossEntropyLoss()
val_loss = 0.0
val_correct = 0
val_total = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        val_correct += (preds == labels).sum().item()
        val_total += labels.size(0)

avg_val_loss = val_loss / len(val_loader)
val_accuracy = val_correct / val_total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")

# ✅ Load test data
test_dataset = datasets.ImageFolder(test_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
print(f"\n✅ Test dataset loaded with {len(test_dataset)} samples.")

# ✅ Test Evaluation
test_loss = 0.0
test_correct = 0
test_total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        test_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        test_correct += (preds == labels).sum().item()
        test_total += labels.size(0)

avg_test_loss = test_loss / len(test_loader)
test_accuracy = test_correct / test_total

print(f"\n📉 Test Loss: {avg_test_loss:.4f}")
print(f"✅ Test Accuracy: {test_accuracy:.4f}")


# %% Cell 21
import os
import zipfile
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np
from google.colab import auth
from google.cloud import storage

# ✅ Authenticate and setup GCS
auth.authenticate_user()
client = storage.Client()
bucket = client.bucket("brain_tumor_dataset_resnet50")

# ✅ Download Model
model_blob = "inceptionv3/best_inceptionv3_299x299_epoch25.pt"
model_path = "/content/best_inceptionv3_299x299_epoch25.pt"
bucket.blob(model_blob).download_to_filename(model_path)

# ✅ Download Dataset
zip_blob = "final_splited_classified_data.zip"
zip_path = "/content/final_splitted_classified_data.zip"
extract_path = "/content/final_data_split"
bucket.blob(zip_blob).download_to_filename(zip_path)
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

# ✅ Directories
val_dir = os.path.join(extract_path, "val")
test_dir = os.path.join(extract_path, "test")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Load Model
model = models.inception_v3(weights=None, aux_logits=True)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Function to Evaluate
def evaluate_model(loader, label="Validation"):
    criterion = nn.CrossEntropyLoss()
    loss_total = 0.0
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
            probs = torch.softmax(outputs, dim=1)
            loss = criterion(outputs, labels)

            loss_total += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    avg_loss = loss_total / len(loader)
    accuracy = correct / total
    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    roc = roc_auc_score(all_labels, all_probs)

    print(f"\n📊 {label} Results")
    print(f"Loss: {avg_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("Confusion Matrix:")
    print(cm)
    print(f"ROC-AUC Score: {roc:.4f}")

# ✅ Load Datasets
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Run Validation First
evaluate_model(val_loader, label="Validation")

# ✅ Then Run Testing
evaluate_model(test_loader, label="Test")


# %% Cell 22
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from google.cloud import storage
from datetime import datetime

# ✅ Paths
model_path = "/content/best_inceptionv3_299x299_epoch25.pt"
val_dir = "/content/final_data_split/val"
test_dir = "/content/final_data_split/test"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ✅ Load Data
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=transform), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Device and Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.inception_v3(weights=None, aux_logits=True)
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ✅ Evaluation Function
def evaluate(loader, name):
    criterion = nn.CrossEntropyLoss()
    loss_total, correct, total = 0.0, 0, 0
    y_true, y_pred, y_probs = [], [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if isinstance(out, tuple):
                out = out[0]
            probs = torch.softmax(out, dim=1)
            loss = criterion(out, y)

            loss_total += loss.item()
            pred = torch.argmax(probs, dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())
            y_probs.extend(probs[:, 1].cpu().numpy())

    loss_avg = loss_total / len(loader)
    acc = correct / total
    roc = roc_auc_score(y_true, y_probs)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    return loss_avg, acc, roc, report, cm

# ✅ Run Evaluation
val_loss, val_acc, val_roc, val_report, val_cm = evaluate(val_loader, "Validation")
test_loss, test_acc, test_roc, test_report, test_cm = evaluate(test_loader, "Test")

# ✅ Save Reports
def save_report_csv():
    def flatten_report(report, dataset):
        rows = []
        for cls, stats in report.items():
            if isinstance(stats, dict):
                rows.append({
                    "Dataset": dataset,
                    "Class": cls,
                    "Precision": stats["precision"],
                    "Recall": stats["recall"],
                    "F1-Score": stats["f1-score"],
                    "Support": stats["support"]
                })
        return rows

    combined_df = pd.DataFrame(flatten_report(val_report, "Validation") +
                               flatten_report(test_report, "Test"))
    summary_df = pd.DataFrame([
        {"Dataset": "Validation", "Loss": val_loss, "Accuracy": val_acc, "ROC-AUC": val_roc},
        {"Dataset": "Test", "Loss": test_loss, "Accuracy": test_acc, "ROC-AUC": test_roc}
    ])
    val_cm_df = pd.DataFrame(val_cm, columns=["Pred 0", "Pred 1"], index=["True 0", "True 1"])
    test_cm_df = pd.DataFrame(test_cm, columns=["Pred 0", "Pred 1"], index=["True 0", "True 1"])

    # Save locally
    combined_df.to_csv(f"/content/inceptionv3_classification_report_{timestamp}.csv", index=False)
    summary_df.to_csv(f"/content/inceptionv3_summary_report_{timestamp}.csv", index=False)
    val_cm_df.to_csv(f"/content/inceptionv3_val_confusion_matrix_{timestamp}.csv")
    test_cm_df.to_csv(f"/content/inceptionv3_test_confusion_matrix_{timestamp}.csv")

    return [
        f"inceptionv3/eval_reports/inceptionv3_classification_report_{timestamp}.csv",
        f"inceptionv3/eval_reports/inceptionv3_summary_report_{timestamp}.csv",
        f"inceptionv3/eval_reports/inceptionv3_val_confusion_matrix_{timestamp}.csv",
        f"inceptionv3/eval_reports/inceptionv3_test_confusion_matrix_{timestamp}.csv"
    ]

# ✅ Upload to GCS
storage_paths = save_report_csv()
for path in storage_paths:
    blob = bucket.blob(path)
    blob.upload_from_filename("/content/" + os.path.basename(path))
    print(f"✅ Uploaded to GCS: gs://{bucket_name}/{path}")
