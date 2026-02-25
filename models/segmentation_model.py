"""
Segmentation model architecture
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import List, Dict


class SegmentationModel(nn.Module):
    """
    Segmentation model wrapper with support for meta-learning
    """
    
    def __init__(self, encoder_name: str = 'resnet34', 
                 encoder_weights: str = 'imagenet',
                 in_channels: int = 3, 
                 classes: int = 1,
                 architecture: str = 'unet'):
        """
        Args:
            encoder_name: Encoder backbone name
            encoder_weights: Pre-trained weights
            in_channels: Number of input channels
            classes: Number of output classes
            architecture: Segmentation architecture ('unet', 'unetplusplus', 'fpn')
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.architecture = architecture
        
        # Create segmentation model
        if architecture == 'unet':
            self.model = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
                activation=None
            )
        elif architecture == 'unetplusplus':
            self.model = smp.UnetPlusPlus(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
                activation=None
            )
        elif architecture == 'fpn':
            self.model = smp.FPN(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
                activation=None
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Identify fast and slow adaptation parameters
        self._identify_adaptation_params()
    
    def _identify_adaptation_params(self):
        """
        Identify which parameters should adapt quickly (fast params)
        and which should adapt slowly (slow params)
        """
        self.fast_param_names = []
        self.slow_param_names = []
        
        for name, param in self.named_parameters():
            # Fast adaptation: batch norm, decoder, and final layers
            if any(x in name for x in ['bn', 'decoder', 'segmentation_head']):
                self.fast_param_names.append(name)
            else:
                self.slow_param_names.append(name)
    
    def get_fast_params(self) -> List[nn.Parameter]:
        """Get parameters for fast adaptation"""
        fast_params = []
        for name, param in self.named_parameters():
            if name in self.fast_param_names:
                fast_params.append(param)
        return fast_params
    
    def get_slow_params(self) -> List[nn.Parameter]:
        """Get parameters for slow adaptation"""
        slow_params = []
        for name, param in self.named_parameters():
            if name in self.slow_param_names:
                slow_params.append(param)
        return slow_params
    
    def forward(self, x):
        """Forward pass"""
        return self.model(x)
    
    def get_param_dict(self) -> Dict[str, torch.Tensor]:
        """Get all parameters as a dictionary"""
        return {name: param for name, param in self.named_parameters()}


class DiceLoss(nn.Module):
    """Dice loss for segmentation"""
    
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C, H, W) - logits
            target: Ground truth (B, C, H, W) - binary
        """
        pred = torch.sigmoid(pred)
        
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined BCE and Dice loss"""
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss
