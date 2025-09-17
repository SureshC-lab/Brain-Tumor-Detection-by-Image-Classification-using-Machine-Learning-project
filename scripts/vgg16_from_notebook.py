# Converted from VGG16_epochs_Vs_Validation.ipynb on 2025-09-12T10:41:40.904431Z
# NOTE: This is a direct export of notebook code cells in order.
# Any Jupyter/Colab magics are preserved as comments if found.


# %% Cell 1
from google.colab import auth
from google.cloud import storage
import zipfile
import os

#For VGG16
auth.authenticate_user()

bucket_name = "brain_tumor_dataset_resnet50"
blob_name = "final_augmented_train_data_224x224.zip"
zip_path = "/content/final_augmented_train_data_224x224.zip"
extract_path = "/content/augmented_train_data_224x224"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(blob_name)
blob.download_to_filename(zip_path)
print("✅ Downloaded dataset zip from GCS")

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
print("✅ Extracted dataset to:", extract_path)

print("📂 Classes:", os.listdir(extract_path))


# %% Cell 2
from google.colab import auth
from google.cloud import storage
import zipfile
import os

auth.authenticate_user()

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


# %% Cell 3
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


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

#  Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 4
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (used during training - for InceptionV3)
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load validation dataset from the correct extracted path
val_path = "/content/final_split_data/val"  # ✅ updated to match folder you have
val_dataset = datasets.ImageFolder(val_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Define loss function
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
        if isinstance(outputs, tuple):  # Handle InceptionV3 aux_logits output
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
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 6
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 7
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 3
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 8
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 9
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 10
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 11
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 7
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 12
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 13
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 14
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 15
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 13
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 16
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 17
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 18
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 19
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 20
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 21
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from google.colab import auth
from google.cloud import storage


# ✅ Hyperparameters – adjust as needed
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.6
EARLY_STOPPING_PATIENCE = 3

# ✅ Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Paths
train_dir = "/content/augmented_train_data_224x224"

# ✅ Image transform for VGG16 (same as ResNet50)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Dataset and DataLoader
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# ✅ Load pretrained VGG16 and update classifier
model = models.vgg16(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze convolutional base

model.classifier[6] = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(model.classifier[6].in_features, 2)
)
model = model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ✅ Training loop with early stopping
best_loss = float('inf')
epochs_no_improve = 0

print("🚀 Starting VGG16 training with early stopping (no saving yet)...\n")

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

    # ✅ Early Stopping Logic (no saving)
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

print(f"\n🏁 VGG16 training complete. You can now save the model manually using:")
print("torch.save(model.state_dict(), '/content/updated_vgg16_224x224.pt')")


# %% Cell 22
import torch
import torch.nn as nn
#validation loss testing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

model.eval()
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

# Final average validation loss and accuracy
avg_val_loss = val_loss / len(val_loader)
val_accuracy = correct / total

print(f"\n📉 Validation Loss: {avg_val_loss:.4f}")
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")


# %% Cell 23
from google.colab import auth
from google.cloud import storage


# ✅ Initialize GCS client
client = storage.Client()
bucket_name = "brain_tumor_dataset_resnet50"  # Your GCS bucket
destination_blob = "vgg16/updated_vgg16_224x224.pt"  # Folder + filename inside bucket

bucket = client.bucket(bucket_name)
blob = bucket.blob(destination_blob)

# ✅ Upload the saved model
blob.upload_from_filename(model_save_path)

print(f"✅ Model uploaded to GCS at: gs://{bucket_name}/{destination_blob}")


# %% Cell 24
from google.colab import auth
from google.cloud import storage
import zipfile
import os

auth.authenticate_user()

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


# %% Cell 25
from google.colab import auth
from google.cloud import storage
import torch
from torchvision import models
import torch.nn as nn

# Step 1: Authenticate
auth.authenticate_user()

# Step 2: Setup GCS client and download model
bucket_name = "brain_tumor_dataset_resnet50"
model_blob_path = "vgg16/updated_vgg16_224x224.pt"
model_local_path = "/content/updated_vgg16_224x224.pt"

client = storage.Client()
bucket = client.bucket(bucket_name)
blob = bucket.blob(model_blob_path)
blob.download_to_filename(model_local_path)
print(f"✅ Downloaded model to: {model_local_path}")

# Step 3: Load the model architecture and weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load base VGG16 architecture
model = models.vgg16(weights=None)

# Modify the final classifier to match what was trained
model.classifier = nn.Sequential(
    nn.Linear(model.classifier[0].in_features, 4096),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(4096, 4096),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(4096, 2)  # Final binary classification layer
)

# Load trained weights with strict=False
model.load_state_dict(torch.load(model_local_path, map_location=device), strict=False)
model = model.to(device)
model.eval()

print("✅ VGG16 model loaded and ready.")


# %% Cell 26
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths
model_path = "/content/updated_vgg16_224x224.pt"  # downloaded earlier
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image Transform (for 224x224 VGG16)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load Custom-Trained VGG16
model = models.vgg16(weights=None)

# Replace the full classifier to match training architecture
model.classifier = nn.Sequential(
    nn.Linear(model.classifier[0].in_features, 4096),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(4096, 4096),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(4096, 2)
)

# Load trained weights with strict=False to avoid mismatch
model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
model = model.to(device)
model.eval()

# ✅ Load Validation and Test Datasets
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
    print(f"\n📊 {label} Results (VGG16)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Evaluate Validation and Test Sets
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")


# %% Cell 27
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Paths
model_path = "/content/updated_vgg16_224x224.pt"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform for 224x224 input
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load model with full classifier replaced
model = models.vgg16(weights=None)
model.classifier = nn.Sequential(
    nn.Linear(model.classifier[0].in_features, 4096),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(4096, 4096),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(4096, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
model = model.to(device)
model.eval()

# ✅ Load test data
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Compute Test Accuracy Only
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

test_accuracy = correct / total
print(f"✅ Test Accuracy: {test_accuracy:.4f}")


# %% Cell 28
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ✅ Paths
model_path = "/content/updated_vgg16_224x224.pt"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Transform (224x224 for VGG16)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load VGG16 Model
model = models.vgg16(weights=None)
model.classifier[6] = nn.Linear(model.classifier[6].in_features, 2)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load test dataset
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=transform), batch_size=32, shuffle=False)

# ✅ Loss Function
criterion = nn.CrossEntropyLoss()

# ✅ Compute Test Loss and Accuracy
test_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        test_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# ✅ Final Metrics
avg_test_loss = test_loss / len(test_loader)
test_accuracy = correct / total

print(f"📉 Test Loss: {avg_test_loss:.4f}")
print(f"✅ Test Accuracy: {test_accuracy:.4f}")


# %% Cell 29
import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# ✅ Paths (VGG16 model and dataset)
model_path = "/content/updated_vgg16_224x224.pt"  # downloaded from GCS earlier
val_dir = "/content/final_split_data/val"
test_dir = "/content/final_split_data/test"

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Image Transform for VGG16 (224x224 input size)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Load VGG16 Model with matching classifier structure
model = models.vgg16(weights=None)
model.classifier[6] = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(4096, 2)
)

# ✅ Load trained weights
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ✅ Load datasets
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
    print(f"\n📊 {label} Results (VGG16)")
    print(f"📉 Loss: {avg_loss:.4f}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("📄 Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("🔍 Confusion Matrix:")
    print(cm)
    print(f"📈 ROC-AUC Score: {roc_auc:.4f}")

# ✅ Evaluate both sets
evaluate_model(val_loader, "Validation")
evaluate_model(test_loader, "Test")
