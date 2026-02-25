"""
Simplified training script for baseline model
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("="*70)
print("SIMPLE BASELINE TRAINING")
print("="*70)

# Import after adding to path
try:
    from config.config import config
    print("✅ Config imported")
except Exception as e:
    print(f"❌ Config import failed: {e}")
    exit(1)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, ConcatDataset
    from tqdm import tqdm
    import json
    import numpy as np
    print("✅ PyTorch imported")
except Exception as e:
    print(f"❌ PyTorch import failed: {e}")
    exit(1)

try:
    from utils.dataset import DatasetRegistry, PolypDataset
    from utils.metrics import compute_all_metrics, MetricTracker
    from models.segmentation_model import SegmentationModel, CombinedLoss
    print("✅ Custom modules imported")
except Exception as e:
    print(f"❌ Custom modules import failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "="*70)
print("STARTING TRAINING")
print("="*70)

# Set random seed
torch.manual_seed(config.SEED)
np.random.seed(config.SEED)

# Set device
device = torch.device('cpu')
print(f"\nUsing device: {device}")

# Load registry
registry_path = config.OUTPUT_ROOT / 'dataset_registry.json'
print(f"\nLoading registry from: {registry_path}")

if not registry_path.exists():
    print(f"❌ Registry not found!")
    print("Please run: python register_datasets.py")
    exit(1)

registry = DatasetRegistry(config.DATA_ROOT)
registry.load(str(registry_path))

# Load splits
splits_path = config.OUTPUT_ROOT / 'train_val_splits.json'
meta_splits_path = config.OUTPUT_ROOT / 'meta_splits.json'

if not splits_path.exists() or not meta_splits_path.exists():
    print(f"❌ Splits not found!")
    print("Please run: python scripts/02_prepare_data.py")
    exit(1)

with open(splits_path, 'r') as f:
    train_val_splits = json.load(f)

with open(meta_splits_path, 'r') as f:
    meta_splits = json.load(f)

train_centers = meta_splits['meta_train']
print(f"\nTraining on centers: {train_centers}")

# Create datasets
print("\nCreating datasets...")
train_datasets = []
val_datasets = []

for center in train_centers:
    if center not in registry.centers:
        print(f"⚠️  {center} not in registry, skipping...")
        continue
    
    all_pairs = registry.get_center_data(center)
    train_names = set(train_val_splits[center]['train'])
    val_names = set(train_val_splits[center]['val'])
    
    train_pairs = [p for p in all_pairs if p['image_name'] in train_names]
    val_pairs = [p for p in all_pairs if p['image_name'] in val_names]
    
    train_dataset = PolypDataset(train_pairs, image_size=config.IMAGE_SIZE, augment=True)
    val_dataset = PolypDataset(val_pairs, image_size=config.IMAGE_SIZE, augment=False)
    
    train_datasets.append(train_dataset)
    val_datasets.append(val_dataset)
    
    print(f"  {center}: {len(train_pairs)} train, {len(val_pairs)} val")

if not train_datasets:
    print("❌ No training data found!")
    exit(1)

# Combine datasets
train_dataset = ConcatDataset(train_datasets)
val_dataset = ConcatDataset(val_datasets)

# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print(f"\nTrain batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")

# Create model
print("\nCreating model...")
model = SegmentationModel(
    encoder_name=config.ENCODER_NAME,
    encoder_weights=config.ENCODER_WEIGHTS,
    in_channels=config.IN_CHANNELS,
    classes=config.NUM_CLASSES
).to(device)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Loss and optimizer
criterion = CombinedLoss()
optimizer = torch.optim.Adam(
    model.parameters(), 
    lr=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY
)

# Learning rate scheduler (fixed for PyTorch 2.10+)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=5
)

# Training loop
print("\n" + "="*70)
print("TRAINING")
print("="*70)

best_dice = 0.0
history = {
    'train_loss': [], 'train_dice': [], 'train_iou': [],
    'val_loss': [], 'val_dice': [], 'val_iou': []
}

for epoch in range(config.NUM_EPOCHS):
    print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
    print("-"*70)
    
    # Train
    model.train()
    train_tracker = MetricTracker()
    
    pbar = tqdm(train_loader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        predictions = model(images)
        loss = criterion(predictions, masks)
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            pred_probs = torch.sigmoid(predictions)
            metrics = compute_all_metrics(pred_probs, masks)
            metrics['loss'] = loss.item()
            train_tracker.update(metrics)
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    train_metrics = train_tracker.get_average()
    
    # Validate
    model.eval()
    val_tracker = MetricTracker()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            predictions = model(images)
            loss = criterion(predictions, masks)
            
            pred_probs = torch.sigmoid(predictions)
            metrics = compute_all_metrics(pred_probs, masks)
            metrics['loss'] = loss.item()
            val_tracker.update(metrics)
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    val_metrics = val_tracker.get_average()
    
    # Update history
    history['train_loss'].append(train_metrics['loss'])
    history['train_dice'].append(train_metrics['dice'])
    history['train_iou'].append(train_metrics['iou'])
    history['val_loss'].append(val_metrics['loss'])
    history['val_dice'].append(val_metrics['dice'])
    history['val_iou'].append(val_metrics['iou'])
    
    # Print metrics
    print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
          f"Dice: {train_metrics['dice']:.4f}, IoU: {train_metrics['iou']:.4f}")
    print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
          f"Dice: {val_metrics['dice']:.4f}, IoU: {val_metrics['iou']:.4f}")
    
    # Learning rate scheduling
    old_lr = optimizer.param_groups[0]['lr']
    scheduler.step(val_metrics['dice'])
    new_lr = optimizer.param_groups[0]['lr']
    if new_lr != old_lr:
        print(f"Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
    
    # Save best model
    if val_metrics['dice'] > best_dice:
        best_dice = val_metrics['dice']
        checkpoint_path = config.CHECKPOINT_DIR / 'baseline_best.pth'
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'dice': best_dice,
            'metrics': val_metrics,
            'history': history
        }, checkpoint_path)
        print(f"✅ Best model saved! Dice: {best_dice:.4f}")
    
    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        checkpoint_path = config.CHECKPOINT_DIR / f'baseline_epoch_{epoch+1}.pth'
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': val_metrics,
            'history': history
        }, checkpoint_path)
        print(f"💾 Checkpoint saved: epoch {epoch+1}")

# Save final history
history_path = config.OUTPUT_ROOT / 'training_history.json'
with open(history_path, 'w') as f:
    json.dump(history, f, indent=2)

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)
print(f"\nBest Dice score: {best_dice:.4f}")
print(f"Model saved to: {config.CHECKPOINT_DIR / 'baseline_best.pth'}")
print(f"History saved to: {history_path}")

# Plot training curves
try:
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], label='Train', marker='o', markersize=4)
    axes[0].plot(epochs, history['val_loss'], label='Val', marker='s', markersize=4)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Dice
    axes[1].plot(epochs, history['train_dice'], label='Train', marker='o', markersize=4)
    axes[1].plot(epochs, history['val_dice'], label='Val', marker='s', markersize=4)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Dice Score')
    axes[1].set_title('Training and Validation Dice')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # IoU
    axes[2].plot(epochs, history['train_iou'], label='Train', marker='o', markersize=4)
    axes[2].plot(epochs, history['val_iou'], label='Val', marker='s', markersize=4)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('IoU Score')
    axes[2].set_title('Training and Validation IoU')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = config.VIS_DIR / 'training_curves.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Training curves saved to: {plot_path}")
    plt.close()
    
except Exception as e:
    print(f"\n⚠️  Could not create plots: {e}")

print("\n" + "="*70)
