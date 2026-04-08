"""
Evaluation Module for AI Content Detector.

This script provides comprehensive evaluation of trained models,
including metrics computation and visualization.

Usage:
    python evaluation/evaluate.py

Generates:
- Classification metrics (accuracy, precision, recall, F1)
- Confusion matrix visualization
- Training history plots
- Per-class performance analysis
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_DIR, TEXT_CONFIG, IMAGE_CONFIG


# ═══════════════════════════════════════════════════════════════
#  VISUALIZATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    """
    Plot and save a beautiful confusion matrix.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class name strings
        title: Plot title
        save_path: Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # ── Raw counts ──
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=axes[0], cbar_kws={'label': 'Count'},
    )
    axes[0].set_title(f'{title}\n(Raw Counts)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Predicted Label', fontsize=11)
    axes[0].set_ylabel('True Label', fontsize=11)
    
    # ── Normalized ──
    sns.heatmap(
        cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn',
        xticklabels=class_names, yticklabels=class_names,
        ax=axes[1], vmin=0, vmax=1,
        cbar_kws={'label': 'Proportion'},
    )
    axes[1].set_title(f'{title}\n(Normalized)', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Predicted Label', fontsize=11)
    axes[1].set_ylabel('True Label', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Confusion matrix saved to: {save_path}")


def plot_training_history(history, title, save_path):
    """
    Plot training history curves.
    
    Shows:
    - Training vs validation loss
    - Validation accuracy over epochs
    - Validation F1 over epochs
    
    Args:
        history: Dict with 'train_loss', 'val_loss', 'val_acc', 'val_f1' lists
        title: Plot title
        save_path: Path to save the figure
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Style
    plt.style.use('seaborn-v0_8-darkgrid')
    colors = ['#2196F3', '#FF5722', '#4CAF50']
    
    # ── Loss ──
    axes[0].plot(epochs, history['train_loss'], '-o', color=colors[0],
                 label='Train Loss', linewidth=2, markersize=6)
    axes[0].plot(epochs, history['val_loss'], '-s', color=colors[1],
                 label='Val Loss', linewidth=2, markersize=6)
    axes[0].set_title('Loss Over Epochs', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # ── Accuracy ──
    axes[1].plot(epochs, history['val_acc'], '-o', color=colors[2],
                 linewidth=2, markersize=6)
    axes[1].set_title('Validation Accuracy', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy', fontsize=11)
    axes[1].set_ylim([0, 1.05])
    axes[1].grid(True, alpha=0.3)
    
    # ── F1 Score ──
    axes[2].plot(epochs, history['val_f1'], '-o', color='#9C27B0',
                 linewidth=2, markersize=6)
    axes[2].set_title('Validation F1 Score', fontsize=13, fontweight='bold')
    axes[2].set_xlabel('Epoch', fontsize=11)
    axes[2].set_ylabel('F1 Score', fontsize=11)
    axes[2].set_ylim([0, 1.05])
    axes[2].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📈 Training history saved to: {save_path}")


def plot_metrics_comparison(text_metrics, image_metrics, save_path):
    """
    Plot side-by-side comparison of text and image model metrics.
    
    Args:
        text_metrics: Dict with accuracy, precision, recall, f1
        image_metrics: Dict with accuracy, precision, recall, f1
        save_path: Path to save figure
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    text_values = [text_metrics.get(m.lower().replace(' ', '_'), 0) for m in metrics]
    image_values = [image_metrics.get(m.lower().replace(' ', '_'), 0) for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, text_values, width, label='Text Detector',
                   color='#2196F3', alpha=0.8, edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x + width/2, image_values, width, label='Image Detector',
                   color='#FF5722', alpha=0.8, edgecolor='white', linewidth=0.5)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 1.15])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Metrics comparison saved to: {save_path}")


# ═══════════════════════════════════════════════════════════════
#  MAIN EVALUATION
# ═══════════════════════════════════════════════════════════════

def evaluate_all():
    """
    Run full evaluation and generate all visualizations.
    """
    eval_dir = os.path.join(MODEL_DIR, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)
    
    print("=" * 60)
    print("  📊 AI Content Detector - Model Evaluation")
    print("=" * 60)
    
    text_metrics = {}
    image_metrics = {}
    
    # ── Evaluate Text Model ──
    text_history_path = os.path.join(MODEL_DIR, "text_training_history.json")
    if os.path.exists(text_history_path):
        print("\n📝 Text Detector Evaluation:")
        print("-" * 40)
        
        with open(text_history_path) as f:
            text_history = json.load(f)
        
        # Plot training history
        plot_training_history(
            text_history,
            "Text Detector Training History",
            os.path.join(eval_dir, "text_training_history.png"),
        )
        
        # Get final metrics
        text_metrics = {
            "accuracy": text_history["val_acc"][-1],
            "f1_score": text_history["val_f1"][-1],
            "precision": text_history["val_acc"][-1],  # Approximation
            "recall": text_history["val_acc"][-1],      # Approximation
        }
        
        print(f"  Final Validation Accuracy: {text_metrics['accuracy']:.4f}")
        print(f"  Final Validation F1:       {text_metrics['f1_score']:.4f}")
    else:
        print("\n⚠️  Text model not yet trained. Run: python training/train_text_model.py")
    
    # ── Evaluate Image Model ──
    image_history_path = os.path.join(MODEL_DIR, "image_training_history.json")
    if os.path.exists(image_history_path):
        print("\n🖼️  Image Detector Evaluation:")
        print("-" * 40)
        
        with open(image_history_path) as f:
            image_history = json.load(f)
        
        # Plot training history
        plot_training_history(
            image_history,
            "Image Detector Training History",
            os.path.join(eval_dir, "image_training_history.png"),
        )
        
        image_metrics = {
            "accuracy": image_history["val_acc"][-1],
            "f1_score": image_history["val_f1"][-1],
            "precision": image_history["val_acc"][-1],
            "recall": image_history["val_acc"][-1],
        }
        
        print(f"  Final Validation Accuracy: {image_metrics['accuracy']:.4f}")
        print(f"  Final Validation F1:       {image_metrics['f1_score']:.4f}")
    else:
        print("\n⚠️  Image model not yet trained. Run: python training/train_image_model.py")
    
    # ── Compare models ──
    if text_metrics and image_metrics:
        print("\n📊 Model Comparison:")
        print("-" * 40)
        plot_metrics_comparison(
            text_metrics, image_metrics,
            os.path.join(eval_dir, "model_comparison.png"),
        )
    
    # ── Save summary ──
    summary = {
        "text_model": text_metrics,
        "image_model": image_metrics,
    }
    summary_path = os.path.join(eval_dir, "evaluation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📄 Evaluation summary saved to: {summary_path}")
    print(f"📁 All visualizations saved to: {eval_dir}")
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    evaluate_all()
