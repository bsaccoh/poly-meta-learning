"""
Model-Agnostic Meta-Learning (MAML) implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import List, Tuple, Optional
import copy
from collections import OrderedDict


class MAML:
    """
    Model-Agnostic Meta-Learning for polyp segmentation
    """
    
    def __init__(self, model: nn.Module, 
                 inner_lr: float = 0.01,
                 outer_lr: float = 0.001,
                 inner_steps: int = 5,
                 first_order: bool = False,
                 device: str = 'cuda'):
        """
        Args:
            model: Base segmentation model
            inner_lr: Learning rate for inner loop (task adaptation)
            outer_lr: Learning rate for outer loop (meta-update)
            inner_steps: Number of gradient steps in inner loop
            first_order: Use first-order approximation (faster but less accurate)
            device: Device to run on
        """
        self.model = model.to(device)
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.first_order = first_order
        self.device = device
        
        # Meta-optimizer
        self.meta_optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=outer_lr
        )
        
        # Loss function
        from models.segmentation_model import CombinedLoss
        self.loss_fn = CombinedLoss()
    
    def inner_loop(self, support_loader: DataLoader) -> OrderedDict:
        """
        Perform inner loop adaptation on support set
        
        Args:
            support_loader: DataLoader for support set
            
        Returns:
            Adapted parameters
        """
        # Clone current parameters
        adapted_params = OrderedDict()
        for name, param in self.model.named_parameters():
            adapted_params[name] = param.clone()
        
        # Perform gradient steps on support set
        for step in range(self.inner_steps):
            total_loss = 0.0
            
            for images, masks in support_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass with adapted parameters
                predictions = self._forward_with_params(images, adapted_params)
                loss = self.loss_fn(predictions, masks)
                total_loss += loss
            
            # Compute gradients
            grads = torch.autograd.grad(
                total_loss,
                adapted_params.values(),
                create_graph=not self.first_order,
                allow_unused=True
            )
            
            # Update adapted parameters
            adapted_params = OrderedDict()
            for (name, param), grad in zip(self.model.named_parameters(), grads):
                if grad is not None:
                    adapted_params[name] = param - self.inner_lr * grad
                else:
                    adapted_params[name] = param
        
        return adapted_params
    
    def _forward_with_params(self, x: torch.Tensor, 
                            params: OrderedDict) -> torch.Tensor:
        """
        Forward pass using custom parameters
        
        Args:
            x: Input tensor
            params: Custom parameters to use
            
        Returns:
            Model output
        """
        # This is a simplified version - you may need to use
        # torch.nn.utils.stateless.functional_call for complex models
        
        # For now, temporarily replace model parameters
        original_params = OrderedDict()
        for name, param in self.model.named_parameters():
            original_params[name] = param.data.clone()
            param.data = params[name]
        
        # Forward pass
        output = self.model(x)
        
        # Restore original parameters
        for name, param in self.model.named_parameters():
            param.data = original_params[name]
        
        return output
    
    def meta_train_step(self, task_batch: List[Tuple[DataLoader, DataLoader]]) -> float:
        """
        Perform one meta-training step
        
        Args:
            task_batch: List of (support_loader, query_loader) tuples
            
        Returns:
            Meta-loss value
        """
        meta_loss = 0.0
        
        for support_loader, query_loader in task_batch:
            # Inner loop: adapt to support set
            adapted_params = self.inner_loop(support_loader)
            
            # Evaluate on query set
            for images, masks in query_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                predictions = self._forward_with_params(images, adapted_params)
                loss = self.loss_fn(predictions, masks)
                meta_loss += loss
        
        # Meta-update
        meta_loss = meta_loss / len(task_batch)
        
        self.meta_optimizer.zero_grad()
        meta_loss.backward()
        self.meta_optimizer.step()
        
        return meta_loss.item()
    
    def adapt(self, support_loader: DataLoader, steps: Optional[int] = None):
        """
        Adapt model to new task
        
        Args:
            support_loader: DataLoader for support set
            steps: Number of adaptation steps (uses self.inner_steps if None)
        """
        if steps is None:
            steps = self.inner_steps
        
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.inner_lr)
        
        self.model.train()
        for step in range(steps):
            for images, masks in support_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.model(images)
                loss = self.loss_fn(predictions, masks)
                loss.backward()
                optimizer.step()
    
    def save_checkpoint(self, filepath: str, epoch: int, meta_loss: float):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.meta_optimizer.state_dict(),
            'meta_loss': meta_loss,
            'inner_lr': self.inner_lr,
            'outer_lr': self.outer_lr,
            'inner_steps': self.inner_steps
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.meta_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Checkpoint loaded from {filepath}")
        return checkpoint['epoch'], checkpoint['meta_loss']
