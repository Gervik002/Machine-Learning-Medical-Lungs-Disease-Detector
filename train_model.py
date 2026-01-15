import os
import random
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

# --- Reproducibility ---
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# --- Konfigurasi ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
NUM_CLASSES = 3  # NORMAL, PNEUMONIA, LUNG CANCER

# Path dataset (pastikan folder ini berisi subfolder untuk masing-masing kelas)
TRAIN_DIR = "train"
TEST_DIR = "test"
MODEL_SAVE_PATH = "lungsdesease.pth"

# Classes mapping (sesuaikan nama folder)
CLASS_NAMES = ["NORMAL", "PNEUMONIA", "LUNGCANCER"]

# --- Data Augmentation & Normalization ---
def clahe_pil(img: Image.Image) -> Image.Image:
    """Apply CLAHE to a PIL image (returns RGB PIL image).
    Falls back to identity if cv2 is not available.
    """
    if not HAS_CV2:
        return img
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(arr)
    # replicate to 3 channels
    rgb = cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb)


# Base training transform (quality-normalization and extra augmentations added dynamically)
base_train_transforms = [
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
]

quality_augments = [
    transforms.RandomApply([transforms.Lambda(lambda x: clahe_pil(x))], p=0.6),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.5))], p=0.3),
    transforms.RandomApply([transforms.RandomAdjustSharpness(1.5)], p=0.3),
]

train_transform = transforms.Compose(base_train_transforms + quality_augments + [
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    # apply a milder CLAHE to test images if available to normalize quality
    transforms.Lambda(lambda x: clahe_pil(x) if HAS_CV2 else x),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Custom Dataset ---
class LungsDataset(Dataset):
    def __init__(self, root_dir, transform=None, allowed_ext=None):
        self.transform = transform
        self.images = []
        self.labels = []
        self.root_dir = root_dir
        if allowed_ext is None:
            allowed_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tif', '.tiff')
        self.allowed_ext = allowed_ext

        print(f"\nLoading images from: {os.path.abspath(root_dir)}")
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"  WARNING: class folder not found: {class_dir}")
                continue
            img_count = 0
            for fname in os.listdir(class_dir):
                if fname.startswith('.'):
                    continue
                if not fname.lower().endswith(self.allowed_ext):
                    continue
                path = os.path.join(class_dir, fname)
                if os.path.isfile(path):
                    self.images.append(path)
                    self.labels.append(class_idx)
                    img_count += 1
            print(f"  Loaded {img_count} images from {class_name}")

        if len(self.images) == 0:
            print("  WARNING: No images found. Check dataset paths and folder names.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, label
        except (UnidentifiedImageError, OSError) as e:
            # Skip corrupted/unreadable images
            print(f"  Skipping unreadable image: {img_path} ({e})")
            return None, None

# Custom collate to skip Nones
def collate_fn(batch):
    batch = [b for b in batch if b[0] is not None and b[1] is not None]
    if len(batch) == 0:
        return torch.empty(0), torch.empty(0, dtype=torch.long)
    imgs, labels = zip(*batch)
    imgs = torch.stack(imgs, 0)
    labels = torch.tensor(labels, dtype=torch.long)
    return imgs, labels

# --- Model Setup ---
def create_model(num_classes=3, pretrained=True):
    if pretrained:
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
    else:
        weights = None
    model = models.densenet121(weights=weights)
    # ensure ReLU inplace False for gradcam safety
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, num_classes)
    return model

# --- Training / Validation functions ---
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels in pbar:
        if images.numel() == 0:
            continue
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=loss.item(), acc=100 * correct / total)
    epoch_loss = running_loss / max(total, 1)
    epoch_acc = 100 * correct / max(total, 1)
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        pbar = tqdm(loader, desc="Val", leave=False)
        for images, labels in pbar:
            if images.numel() == 0:
                continue
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=loss.item(), acc=100 * correct / total)
    epoch_loss = running_loss / max(total, 1)
    epoch_acc = 100 * correct / max(total, 1)
    return epoch_loss, epoch_acc

# --- Main training loop ---
def main(args):
    print(f"Using device: {DEVICE}")
    print(f"Loading datasets from {TRAIN_DIR} and {TEST_DIR}")

    # choose transforms based on quality_normalize flag (train_transform already includes quality augs)
    train_dataset = LungsDataset(TRAIN_DIR, transform=train_transform if args.quality_normalize else transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]))
    test_dataset = LungsDataset(TEST_DIR, transform=test_transform)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        print("ERROR: train or test dataset is empty. Aborting.")
        return

    # Use num_workers=0 on Windows / to avoid worker issues for now
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, collate_fn=collate_fn)

    model = create_model(num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # checkpoint / resume support
    start_epoch = 1
    best_val_acc = 0.0
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Loading checkpoint from {args.resume}")
            ckpt = torch.load(args.resume, map_location=DEVICE)
            if 'model_state_dict' in ckpt:
                model.load_state_dict(ckpt['model_state_dict'])
            else:
                model.load_state_dict(ckpt)
            if 'optimizer_state_dict' in ckpt and isinstance(ckpt['optimizer_state_dict'], dict):
                try:
                    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                except Exception:
                    print("Warning: could not load optimizer state")
            if 'scheduler_state_dict' in ckpt and 'scheduler_state_dict' in locals():
                try:
                    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                except Exception:
                    pass
            start_epoch = ckpt.get('epoch', 0) + 1
            best_val_acc = ckpt.get('best_val_acc', 0.0)
            print(f"Resuming from epoch {start_epoch}, best val acc {best_val_acc}")
        else:
            print(f"Resume checkpoint not found: {args.resume}")

    train_losses, train_accs, val_losses, val_accs = [], [], [], []

    print(f"\nStarting training for {NUM_EPOCHS} epochs... (from epoch {start_epoch})")
    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, test_loader, criterion, DEVICE)

        scheduler.step()

        train_losses.append(train_loss); train_accs.append(train_acc)
        val_losses.append(val_loss); val_accs.append(val_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")

        # save last checkpoint every epoch
        ckpt = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_acc': best_val_acc
        }
        torch.save(ckpt, 'checkpoint_last.pth')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            # also save best checkpoint
            ckpt['best_val_acc'] = best_val_acc
            torch.save(ckpt, 'checkpoint_best.pth')
            print(f"  Saved best model to {MODEL_SAVE_PATH} (Val Acc: {best_val_acc:.2f}%)")

    # Plot history
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label='train_loss'); plt.plot(val_losses, label='val_loss')
    plt.legend(); plt.title('Loss'); plt.grid()
    plt.subplot(1,2,2)
    plt.plot(train_accs, label='train_acc'); plt.plot(val_accs, label='val_acc')
    plt.legend(); plt.title('Accuracy'); plt.grid()
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    print("Training finished. History saved to training_history.png")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train DenseNet on lungs dataset')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from (checkpoint_last.pth or checkpoint_best.pth)')
    parser.add_argument('--quality-normalize', dest='quality_normalize', action='store_true', help='Enable quality-normalization and quality augmentations (CLAHE/blur/sharpen)')
    parser.add_argument('--no-quality-normalize', dest='quality_normalize', action='store_false', help='Disable quality-normalization')
    parser.set_defaults(quality_normalize=True)
    args = parser.parse_args()
    main(args)