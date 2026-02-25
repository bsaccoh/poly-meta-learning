"""
Visualization utilities
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
from pathlib import Path
from typing import List, Optional
import seaborn as sns


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    """
    Denormalize image tensor for visualization
    
    Args:
        image: Normalized image tensor (C, H, W)
        
    Returns:
        Denormalized numpy array (H, W, C)
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    image = image.cpu().numpy().transpose(1, 2, 0)
    image = std * image + mean
    image = np.clip(image, 0, 1)
    
    return image


def visualize_batch(images: torch.Tensor, masks: torch.Tensor, 
                   predictions: Optional[torch.Tensor] = None,
                   num_samples: int = 4, save_path: Optional[Path] = None):
    """
    Visualize a batch of images, masks, and predictions
    
    Args:
        images: Batch of images (B, C, H, W)
        masks: Batch of ground truth masks (B, 1, H, W)
        predictions: Batch of predicted masks (B, 1, H, W)
        num_samples: Number of samples to visualize
        save_path: Path to save the figure
    """
    num_samples = min(num_samples, images.shape[0])
    
    if predictions is not None:
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
        cols = 3
    else:
        fig, axes = plt.subplots(num_samples, 2, figsize=(8, 4 * num_samples))
        cols = 2
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Denormalize and display image
        img = denormalize_image(images[i])
        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Image')
        axes[i, 0].axis('off')
        
        # Display ground truth mask
        mask = masks[i, 0].cpu().numpy()
        axes[i, 1].imshow(mask, cmap='gray')
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        # Display prediction if available
        if predictions is not None:
            pred = predictions[i, 0].cpu().numpy()
            axes[i, 2].imshow(pred, cmap='gray')
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()


def visualize_overlay(image: torch.Tensor, mask: torch.Tensor, 
                     prediction: Optional[torch.Tensor] = None,
                     alpha: float = 0.5, save_path: Optional[Path] = None):
    """
    Visualize image with mask overlay
    
    Args:
        image: Image tensor (C, H, W)
        mask: Ground truth mask (1, H, W)
        prediction: Predicted mask (1, H, W)
        alpha: Transparency for overlay
        save_path: Path to save the figure
    """
    img = denormalize_image(image)
    mask_np = mask[0].cpu().numpy()
    
    if prediction is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Original image
    axes[0].imshow(img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Image with ground truth overlay
    axes[1].imshow(img)
    axes[1].imshow(mask_np, cmap='Reds', alpha=alpha * mask_np)
    axes[1].set_title('Ground Truth Overlay')
    axes[1].axis('off')
    
    # Image with prediction overlay
    if prediction is not None:
        pred_np = prediction[0].cpu().numpy()
        axes[2].imshow(img)
        axes[2].imshow(pred_np, cmap='Greens', alpha=alpha * pred_np)
        axes[2].set_title('Prediction Overlay')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_training_history(history: dict, save_path: Optional[Path] = None):
    """
    Plot training history
    
    Args:
        history: Dictionary with 'train' and 'val' keys containing metric lists
        save_path: Path to save the figure
    """
    metrics = list(history['train'].keys())
    num_metrics = len(metrics)
    
    fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 4))
    
    if num_metrics == 1:
        axes = [axes]
    
    for idx, metric in enumerate(metrics):
        axes[idx].plot(history['train'][metric], label='Train', marker='o')
        if 'val' in history and metric in history['val']:
            axes[idx].plot(history['val'][metric], label='Validation', marker='s')
        
        axes[idx].set_xlabel('Epoch')
        axes[idx].set_ylabel(metric.capitalize())
        axes[idx].set_title(f'{metric.capitalize()} over Epochs')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_center_comparison(results: dict, save_path: Optional[Path] = None):
    """
    Plot comparison of metrics across different centers
    
    Args:
        results: Dictionary with center names as keys and metric dicts as values
        save_path: Path to save the figure
    """
    centers = list(results.keys())
    metrics = list(results[centers[0]].keys())
    
    x = np.arange(len(centers))
    width = 0.15
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for idx, metric in enumerate(metrics):
        values = [results[center][metric] for center in centers]
        offset = width * (idx - len(metrics) / 2)
        ax.bar(x + offset, values, width, label=metric.capitalize())
    
    ax.set_xlabel('Medical Center')
    ax.set_ylabel('Score')
    ax.set_title('Performance Comparison Across Centers')
    ax.set_xticks(x)
    ax.set_xticklabels(centers, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix_style(pred: np.ndarray, target: np.ndarray,
                                save_path: Optional[Path] = None):
    """
    Plot pixel-wise confusion matrix for segmentation
    
    Args:
        pred: Binary prediction (H, W)
        target: Binary ground truth (H, W)
        save_path: Path to save the figure
    """
    # Calculate pixel-wise metrics
    true_positive = np.sum((pred == 1) & (target == 1))
    true_negative = np.sum((pred == 0) & (target == 0))
    false_positive = np.sum((pred == 1) & (target == 0))
    false_negative = np.sum((pred == 0) & (target == 1))
    
    confusion = np.array([[true_negative, false_positive],
                                                  [false_negative, true_positive]])
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'],
                cbar_kws={'label': 'Pixel Count'})
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Pixel-wise Confusion Matrix')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def create_comparison_grid(images: List[np.ndarray], titles: List[str],
                          save_path: Optional[Path] = None):
    """
    Create a grid of images for comparison
    
    Args:
        images: List of images to display
        titles: List of titles for each image
        save_path: Path to save the figure
    """
    n = len(images)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    
    for idx, (img, title) in enumerate(zip(images, titles)):
        if len(img.shape) == 2:
            axes[idx].imshow(img, cmap='gray')
        else:
            axes[idx].imshow(img)
        axes[idx].set_title(title)
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(n, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()
