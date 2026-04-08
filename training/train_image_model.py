"""
Training Pipeline for Image Detection Model.

This script trains the EfficientNet-B0 based image detector on a dataset
of AI-generated vs real images.

Usage:
    python training/train_image_model.py

The script will:
1. Generate/load a training dataset
2. Apply data augmentation and preprocessing
3. Train the EfficientNet-based detector
4. Evaluate on a held-out test set
5. Save the best model to models/image_detector.pt

Dataset Structure:
    data/images/
    ├── real/          # Real photographs
    │   ├── img001.jpg
    │   └── ...
    └── ai_generated/  # AI-generated images
        ├── img001.jpg
        └── ...

For real datasets, download from:
- https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
- https://huggingface.co/datasets/poloclub/diffusiondb
"""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import IMAGE_CONFIG, MODEL_DIR, DATA_DIR
from backend.image_detector import ImageDetectorModel, get_image_transforms


# ═══════════════════════════════════════════════════════════════
#  SET RANDOM SEEDS
# ═══════════════════════════════════════════════════════════════

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()


# ═══════════════════════════════════════════════════════════════
#  DATASET CLASS
# ═══════════════════════════════════════════════════════════════

class ImageDetectionDataset(Dataset):
    """
    PyTorch Dataset for image detection.
    
    Expects:
    - image_paths: List of file paths to images
    - labels: List of integer labels (0=real, 1=AI-generated)
    - transform: torchvision transform pipeline
    """
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or get_image_transforms(training=False)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            # Create a blank image if file can't be loaded
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
        }


# ═══════════════════════════════════════════════════════════════
#  SAMPLE DATASET GENERATOR
# ═══════════════════════════════════════════════════════════════

def generate_sample_dataset(num_samples=200):
    """
    Generate a sample image dataset for training demonstration.
    
    Creates synthetic images with characteristics that mimic
    real vs AI-generated image differences:
    - Real images: contain natural noise, varied textures
    - AI images: smoother, more uniform patterns
    
    FOR BEST RESULTS, use real datasets:
    - CIFAKE: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
    - GenImage: https://github.com/GenImage-Dataset/GenImage
    
    Args:
        num_samples: Number of images per class
    """
    print(f"[Dataset] Generating {num_samples * 2} sample images...")
    
    real_dir = os.path.join(DATA_DIR, "images", "real")
    ai_dir = os.path.join(DATA_DIR, "images", "ai_generated")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(ai_dir, exist_ok=True)
    
    for i in tqdm(range(num_samples), desc="Generating real images"):
        # Create images with more natural, noisy patterns
        img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        
        # Add natural textures - real photos have irregular patterns
        # Add gaussian blur to simulate lens effects
        from PIL import ImageFilter
        pil_img = Image.fromarray(img)
        pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0)))
        
        # Add some structure
        img_arr = np.array(pil_img)
        # Add gradient (mimics lighting)
        gradient = np.linspace(0.7, 1.3, 224).reshape(1, 224, 1)
        img_arr = np.clip(img_arr * gradient, 0, 255).astype(np.uint8)
        
        # Add sensor noise (characteristic of real photos)
        noise = np.random.normal(0, random.uniform(5, 20), img_arr.shape)
        img_arr = np.clip(img_arr.astype(np.float64) + noise, 0, 255).astype(np.uint8)
        
        Image.fromarray(img_arr).save(os.path.join(real_dir, f"real_{i:04d}.png"))
    
    for i in tqdm(range(num_samples), desc="Generating AI-like images"):
        # Create images with smoother, more uniform patterns
        # AI images tend to have less noise and more regular patterns
        
        # Start with smooth gradients (AI images often have these)
        x = np.linspace(0, 1, 224)
        y = np.linspace(0, 1, 224)
        X, Y = np.meshgrid(x, y)
        
        # Create multi-channel smooth image
        r = np.sin(X * random.uniform(2, 8) * np.pi) * 127 + 128
        g = np.cos(Y * random.uniform(2, 8) * np.pi) * 127 + 128
        b = np.sin((X + Y) * random.uniform(1, 4) * np.pi) * 127 + 128
        
        img = np.stack([r, g, b], axis=-1).astype(np.uint8)
        
        # Add very slight noise (AI images have less noise)
        noise = np.random.normal(0, 2, img.shape)
        img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
        
        Image.fromarray(img).save(os.path.join(ai_dir, f"ai_{i:04d}.png"))
    
    print(f"[Dataset] Generated {num_samples * 2} images")
    print(f"  Real images: {real_dir}")
    print(f"  AI images:   {ai_dir}")


def load_dataset():
    """
    Load image dataset from directory structure.
    
    Returns:
        image_paths: List of file paths
        labels: List of labels (0=real, 1=AI)
    """
    real_dir = os.path.join(DATA_DIR, "images", "real")
    ai_dir = os.path.join(DATA_DIR, "images", "ai_generated")
    
    # Check if data exists
    if not os.path.exists(real_dir) or not os.path.exists(ai_dir):
        print("[Dataset] No image dataset found. Generating sample data...")
        print("[Dataset] NOTE: For best results, use a real dataset!")
        generate_sample_dataset(num_samples=200)
    
    image_paths = []
    labels = []
    
    # Load real images (label = 0)
    extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
    for f in os.listdir(real_dir):
        if os.path.splitext(f)[1].lower() in extensions:
            image_paths.append(os.path.join(real_dir, f))
            labels.append(0)
    
    # Load AI images (label = 1)
    for f in os.listdir(ai_dir):
        if os.path.splitext(f)[1].lower() in extensions:
            image_paths.append(os.path.join(ai_dir, f))
            labels.append(1)
    
    print(f"[Dataset] Loaded {len(image_paths)} images")
    print(f"  Real:         {labels.count(0)}")
    print(f"  AI-Generated: {labels.count(1)}")
    
    return image_paths, labels


# ═══════════════════════════════════════════════════════════════
#  TRAINING LOOP
# ═══════════════════════════════════════════════════════════════

def train_model():
    """
    Main training function for image detection model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Training] Using device: {device}")
    
    # ── Step 1: Load dataset ──
    image_paths, labels = load_dataset()
    
    # ── Step 2: Split dataset ──
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels,
        test_size=0.2, random_state=42, stratify=labels,
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=0.5, random_state=42, stratify=temp_labels,
    )
    
    print(f"\n[Training] Split sizes:")
    print(f"  Train:      {len(train_paths)}")
    print(f"  Validation: {len(val_paths)}")
    print(f"  Test:       {len(test_paths)}")
    
    # ── Step 3: Create data loaders ──
    train_transform = get_image_transforms(training=True)
    val_transform = get_image_transforms(training=False)
    
    train_dataset = ImageDetectionDataset(train_paths, train_labels, train_transform)
    val_dataset = ImageDetectionDataset(val_paths, val_labels, val_transform)
    test_dataset = ImageDetectionDataset(test_paths, test_labels, val_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=IMAGE_CONFIG["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=IMAGE_CONFIG["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=IMAGE_CONFIG["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    
    # ── Step 4: Initialize model ──
    model = ImageDetectorModel(pretrained=True)
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model] Total parameters: {total_params:,}")
    print(f"[Model] Trainable parameters: {trainable_params:,}")
    
    # ── Optimizer ──
    optimizer = AdamW(
        model.parameters(),
        lr=IMAGE_CONFIG["learning_rate"],
        weight_decay=IMAGE_CONFIG["weight_decay"],
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=IMAGE_CONFIG["num_epochs"] * len(train_loader),
    )
    
    criterion = nn.CrossEntropyLoss()
    
    # ── Step 5: Training loop ──
    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": []}
    
    print(f"\n[Training] Starting training for {IMAGE_CONFIG['num_epochs']} epochs...")
    print("=" * 70)
    
    for epoch in range(IMAGE_CONFIG["num_epochs"]):
        # ── Train ──
        model.train()
        train_loss = 0.0
        train_preds, train_true = [], []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{IMAGE_CONFIG['num_epochs']}")
        
        for batch in pbar:
            images = batch["image"].to(device)
            labels_batch = batch["label"].to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels_batch)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            preds = logits.argmax(dim=-1).cpu().numpy()
            train_preds.extend(preds)
            train_true.extend(labels_batch.cpu().numpy())
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = accuracy_score(train_true, train_preds)
        
        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_preds, val_true = [], []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels_batch = batch["label"].to(device)
                
                logits = model(images)
                loss = criterion(logits, labels_batch)
                
                val_loss += loss.item()
                preds = logits.argmax(dim=-1).cpu().numpy()
                val_preds.extend(preds)
                val_true.extend(labels_batch.cpu().numpy())
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_true, val_preds)
        val_f1 = f1_score(val_true, val_preds, average="weighted")
        
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)
        
        print(f"\n  Epoch {epoch+1}/{IMAGE_CONFIG['num_epochs']}:")
        print(f"    Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"    Val Loss:   {avg_val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_f1": val_f1,
                "val_acc": val_acc,
                "config": IMAGE_CONFIG,
            }, IMAGE_CONFIG["model_path"])
            print(f"    ✅ Best model saved! (F1: {val_f1:.4f})")
    
    # ── Step 6: Test evaluation ──
    print("\n" + "=" * 70)
    print("[Evaluation] Running on test set...")
    
    checkpoint = torch.load(IMAGE_CONFIG["model_path"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    test_preds, test_true = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            labels_batch = batch["label"].to(device)
            
            logits = model(images)
            preds = logits.argmax(dim=-1).cpu().numpy()
            test_preds.extend(preds)
            test_true.extend(labels_batch.cpu().numpy())
    
    print("\n📊 Test Set Results:")
    print("-" * 50)
    print(f"  Accuracy:  {accuracy_score(test_true, test_preds):.4f}")
    print(f"  Precision: {precision_score(test_true, test_preds, average='weighted'):.4f}")
    print(f"  Recall:    {recall_score(test_true, test_preds, average='weighted'):.4f}")
    print(f"  F1 Score:  {f1_score(test_true, test_preds, average='weighted'):.4f}")
    
    print("\n📋 Classification Report:")
    print(classification_report(
        test_true, test_preds,
        target_names=IMAGE_CONFIG["class_names"],
    ))
    
    print("\n🔲 Confusion Matrix:")
    cm = confusion_matrix(test_true, test_preds)
    print(f"  {cm}")
    
    # Save history
    history_path = os.path.join(MODEL_DIR, "image_training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    
    print(f"\n[Training] ✅ Image model training complete!")
    print(f"[Training] Model saved to: {IMAGE_CONFIG['model_path']}")
    
    return model, history


if __name__ == "__main__":
    train_model()
