"""
Evaluation metrics for segmentation
"""

import torch
import numpy as np
from typing import Tuple


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, 
                     smooth: float = 1e-6) -> float:
    """
    Calculate Dice coefficient
    
    Args:
        pred: Predicted mask (B, 1, H, W) or (B, H, W)
        target: Ground truth mask (B, 1, H, W) or (B, H, W)
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dice coefficient
    """
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice.item()


def iou_score(pred: torch.Tensor, target: torch.Tensor, 
              smooth: float = 1e-6) -> float:
    """
    Calculate Intersection over Union (IoU)
    
    Args:
        pred: Predicted mask
        target: Ground truth mask
        smooth: Smoothing factor
        
    Returns:
        IoU score
    """
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def precision_score(pred: torch.Tensor, target: torch.Tensor, 
                    smooth: float = 1e-6) -> float:
    """Calculate precision"""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    true_positive = (pred * target).sum()
    predicted_positive = pred.sum()
    
    precision = (true_positive + smooth) / (predicted_positive + smooth)
    return precision.item()


def recall_score(pred: torch.Tensor, target: torch.Tensor, 
                 smooth: float = 1e-6) -> float:
    """Calculate recall (sensitivity)"""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    true_positive = (pred * target).sum()
    actual_positive = target.sum()
    
    recall = (true_positive + smooth) / (actual_positive + smooth)
    return recall.item()


def f1_score(pred: torch.Tensor, target: torch.Tensor, 
             smooth: float = 1e-6) -> float:
    """Calculate F1 score"""
    prec = precision_score(pred, target, smooth)
    rec = recall_score(pred, target, smooth)
    
    f1 = 2 * (prec * rec) / (prec + rec + smooth)
    return f1


def compute_all_metrics(pred: torch.Tensor, target: torch.Tensor, 
                       threshold: float = 0.5) -> dict:
    """
    Compute all segmentation metrics
    
    Args:
        pred: Predicted probabilities (B, 1, H, W)
        target: Ground truth binary mask (B, 1, H, W)
        threshold: Threshold for converting probabilities to binary
        
    Returns:
        Dictionary of metrics
    """
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    metrics = {
        'dice': dice_coefficient(pred_binary, target),
        'iou': iou_score(pred_binary, target),
        'precision': precision_score(pred_binary, target),
        'recall': recall_score(pred_binary, target),
        'f1': f1_score(pred_binary, target)
    }
    
    return metrics


class MetricTracker:
    """Track metrics during training"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.metrics = {
            'dice': [],
            'iou': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'loss': []
        }
    
    def update(self, metrics_dict: dict):
        """Update metrics with new values"""
        for key, value in metrics_dict.items():
            if key in self.metrics:
                self.metrics[key].append(value)
    
    def get_average(self) -> dict:
        """Get average of all metrics"""
        avg_metrics = {}
        for key, values in self.metrics.items():
            if values:
                avg_metrics[key] = np.mean(values)
            else:
                avg_metrics[key] = 0.0
        return avg_metrics
    
    def get_summary(self) -> str:
        """Get formatted summary string"""
        avg = self.get_average()
        summary = " | ".join([f"{k}: {v:.4f}" for k, v in avg.items()])
        return summary
