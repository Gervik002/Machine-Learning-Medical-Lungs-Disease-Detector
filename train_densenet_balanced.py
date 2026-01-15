import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import DenseNet121_Weights
import torch.optim as optim

# --- Konfigurasi dasar ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

data_dir = "."

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_data = datasets.ImageFolder(root=f"{data_dir}/train", transform=transform)
test_data = datasets.ImageFolder(root=f"{data_dir}/test", transform=transform)

# --- Menangani data tidak seimbang ---
from torch.utils.data import WeightedRandomSampler
import numpy as np

targets = np.array(train_data.targets)
class_counts = np.bincount(targets)
weights = 1. / class_counts
sample_weights = weights[targets]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_data, batch_size=32, sampler=sampler)
val_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# --- Model DenseNet ---
weights = DenseNet121_Weights.IMAGENET1K_V1
model = models.densenet121(weights=weights)
num_features = model.classifier.in_features
model.classifier = nn.Linear(num_features, 2)
model.to(device)

# --- Loss & Optimizer ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# --- Training ---
best_acc = 0
for epoch in range(10):
    model.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validasi
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/10] | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")

    # Simpan model terbaik
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "densenet_pneumonia_best.pth")
        print("💾 Model terbaik disimpan.")

print(f"✅ Training selesai. Akurasi terbaik: {best_acc:.2f}%")
