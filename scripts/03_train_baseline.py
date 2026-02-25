"""
Script 3: Train baseline segmentation model
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter
import json
from tqdm import tqdm
import numpy as np

from config.config import config
from utils.dataset import DatasetRegistry, PolypDataset
from utils.metrics import compute_all_metrics, MetricTracker
from utils.visualization import visualize_batch, plot_training_history
from models.segmentation_model import SegmentationModel, CombinedLoss


def create_dataloaders(registry: DatasetRegistry, centers: list, 
                       batch_size: int = 8):
    """Create train and validation dataloaders"""
    
    # Load train/val splits
    splits_path = config.OUTPUT_ROOT / 'train_val_splits.json'
    with open(splits_path, 'r') as f:
        train_val_splits = json.load(f)
    
    train_datasets = []
    val_datasets = []
    
    for center in centers:
        if center not in registry.centers:
            continue
        
        all_pairs = registry.get_center_data(center)
        
        # Get train and val image names
        train_names = set(train_val_splits[center]['train'])
        val_names = set(train_val_splits[center]['val'])
        
        # Split pairs
        train_pairs = [p for p in all_pairs if p['image_name'] in train_names]
        val_pairs = [p for p in all_pairs if p['image_name'] in val_names]
        
        # Create datasets
        train_dataset = PolypDataset(
            train_pairs, 
            image_size=config.IMAGE_SIZE,
            augment=True
        )
        val_dataset = PolypDataset(
            val_pairs,
            image_size=config.IMAGE_SIZE,
            augment=False
        )
        
        train_datasets.append(train_dataset)
        val_datasets.append(val_dataset)
        
        print(f"{center}: {len(train_pairs)} train, {len(val_pairs)} val")
    
    # Concatenate all datasets
    train_dataset = ConcatDataset(train_datasets)
    val_dataset = ConcatDataset(val_datasets)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    metric_tracker = MetricTracker()
    
    pbar = tqdm(train_loader, desc='Training')
    
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        predictions = model(images)
        loss = criterion(predictions, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Compute metrics
        with torch.no_grad():
            pred_probs = torch.sigmoid(predictions)
            metrics = compute_all_metrics(pred_probs, masks)
            metrics['loss'] = loss.item()
            metric_tracker.update(metrics)
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metric_tracker.get_average()


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    metric_tracker = MetricTracker()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            predictions = model(images)
            loss = criterion(predictions, masks)
            
            # Compute metrics
            pred_probs = torch.sigmoid(predictions)
            metrics = compute_all_metrics(pred_probs, masks)
            metrics['loss'] = loss.item()
            metric_tracker.update(metrics)
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metric_tracker.get_average()


def train_baseline(model, train_loader, val_loader, num_epochs, device):
    """Main training loop"""
    
    # Loss and optimizer
    criterion = CombinedLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    # TensorBoard writer
    writer = SummaryWriter(config.LOG_DIR / 'baseline')
    
    # Training history
    history = {
        'train': {'loss': [], 'dice': [], 'iou': []},
        'val': {'loss': [], 'dice': [], 'iou': []}
    }
    
    best_dice = 0.0
    
    print("\n" + "="*70)
    print("TRAINING BASELINE MODEL")
    print("="*70)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 70)
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        
        # Update history
        for split, metrics in [('train', train_metrics), ('val', val_metrics)]:
            for key in ['loss', 'dice', 'iou']:
                history[split][key].append(metrics[key])
        
        # Log to tensorboard
        for key, value in train_metrics.items():
            writer.add_scalar(f'Train/{key}', value, epoch)
        for key, value in val_metrics.items():
            writer.add_scalar(f'Val/{key}', value, epoch)
        
        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Dice: {train_metrics['dice']:.4f}, IoU: {train_metrics['iou']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Dice: {val_metrics['dice']:.4f}, IoU: {val_metrics['iou']:.4f}")
        
        # Learning rate scheduling
        scheduler.step(val_metrics['dice'])
        
        # Save best model
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            checkpoint_path = config.CHECKPOINT_DIR / 'baseline_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'dice': best_dice,
                'metrics': val_metrics
            }, checkpoint_path)
            print(f"✅ Best model saved! Dice: {best_dice:.4f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = config.CHECKPOINT_DIR / f'baseline_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics
            }, checkpoint_path)
    
    writer.close()
    
    return history


def visualize_predictions(model, val_loader, device, num_samples=4):
    """Visualize model predictions"""
    model.eval()
    
    # Get a batch
    images, masks = next(iter(val_loader))
    images = images.to(device)
    masks = masks.to(device)
    
    with torch.no_grad():
        predictions = model(images)
        predictions = torch.sigmoid(predictions)
    
    # Visualize
    save_path = config.VIS_DIR / 'baseline_predictions.png'
    visualize_batch(images, masks, predictions, num_samples, save_path)


def main():
    """Main function"""
    print("\n" + "="*70)
    print("BASELINE MODEL TRAINING")
    print("="*70)
    
    # Set random seed
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    # Device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load registry
    registry_path = config.OUTPUT_ROOT / 'dataset_registry.json'
    registry = DatasetRegistry(config.DATA_ROOT)
    registry.load(str(registry_path))
    
    # Load meta splits
    with open(config.OUTPUT_ROOT / 'meta_splits.json', 'r') as f:
        meta_splits = json.load(f)
    
    # Use meta-train centers for baseline training
    train_centers = meta_splits['meta_train']
    
    print(f"\nTraining on centers: {train_centers}")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        registry, 
        train_centers,
        batch_size=config.BATCH_SIZE
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = SegmentationModel(
        encoder_name=config.ENCODER_NAME,
        encoder_weights=config.ENCODER_WEIGHTS,
        in_channels=config.IN_CHANNELS,
        classes=config.NUM_CLASSES
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train
    history = train_baseline(
        model, 
        train_loader, 
        val_loader,
        num_epochs=config.NUM_EPOCHS,
        device=device
    )
    
    # Plot training history
    print("\nPlotting training history...")
    plot_save_path = config.VIS_DIR / 'baseline_training_history.png'
    plot_training_history(history, plot_save_path)
    
    # Visualize predictions
    print("\nVisualizing predictions...")
    visualize_predictions(model, val_loader, device)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\nBest model saved to: {config.CHECKPOINT_DIR / 'baseline_best.pth'}")
    print(f"Training history plot: {plot_save_path}")
    print(f"Predictions visualization: {config.VIS_DIR / 'baseline_predictions.png'}")


if __name__ == "__main__":
    main()
