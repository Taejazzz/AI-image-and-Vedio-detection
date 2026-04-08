"""
Configuration file for AI Content Detector.
Contains all hyperparameters, paths, and settings.
"""

import os

# ─── BASE PATHS ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# Create directories if they don't exist
for d in [DATA_DIR, MODEL_DIR, UPLOAD_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── TEXT MODEL CONFIGURATION ────────────────────────────────
TEXT_CONFIG = {
    # Pre-trained model to use as backbone
    "model_name": "roberta-base",
    # Maximum token length for text input
    "max_length": 512,
    # Number of output classes (AI-generated, Human-written)
    "num_classes": 2,
    # Class labels
    "class_names": ["Human-Written", "AI-Generated"],
    # Training hyperparameters
    "batch_size": 16,
    "learning_rate": 2e-5,
    "num_epochs": 5,
    "warmup_steps": 100,
    "weight_decay": 0.01,
    # Model save path
    "model_path": os.path.join(MODEL_DIR, "text_detector.pt"),
    # Stylometric feature dimensions
    "stylometric_features": 8,
}

# ─── IMAGE MODEL CONFIGURATION ──────────────────────────────
IMAGE_CONFIG = {
    # Pre-trained model to use as backbone
    "model_name": "efficientnet_b0",
    # Input image size
    "image_size": 224,
    # Number of output classes (AI-generated, Real)
    "num_classes": 2,
    # Class labels
    "class_names": ["Real Image", "AI-Generated"],
    # Training hyperparameters
    "batch_size": 32,
    "learning_rate": 1e-4,
    "num_epochs": 10,
    "weight_decay": 1e-4,
    # Model save path
    "model_path": os.path.join(MODEL_DIR, "image_detector.pt"),
    # Data augmentation settings
    "augmentation": True,
}

# ─── SERVER CONFIGURATION ────────────────────────────────────
SERVER_CONFIG = {
    "host": "0.0.0.0",
    "port": 5000,
    "debug": True,
    "max_content_length": 16 * 1024 * 1024,  # 16 MB max upload
    "allowed_image_extensions": {"png", "jpg", "jpeg", "webp", "bmp"},
}

# ─── FEATURE EXTRACTION THRESHOLDS ──────────────────────────
DETECTION_THRESHOLDS = {
    "text_confidence_threshold": 0.5,
    "image_confidence_threshold": 0.5,
}
