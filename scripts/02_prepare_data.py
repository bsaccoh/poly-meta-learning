"""
Script 2: Prepare data for meta-learning
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import json
import numpy as np
from config.config import config
from utils.dataset import DatasetRegistry, split_train_val
import matplotlib.pyplot as plt


def create_meta_splits(registry: DatasetRegistry):
    """Create meta-train, meta-val, and meta-test splits"""
    print("="*70)
    print("CREATING META-LEARNING SPLITS")
    print("="*70)
    
    # Define splits based on config
    meta_splits = {
        'meta_train': config.META_TRAIN_CENTERS,
        'meta_val': config.META_VAL_CENTERS,
        'meta_test': config.META_TEST_CENTERS
    }
    
    print("\nMeta-Learning Split Strategy:")
    print(f"  Meta-Train Centers: {meta_splits['meta_train']}")
    print(f"  Meta-Val Centers: {meta_splits['meta_val']}")
    print(f"  Meta-Test Centers: {meta_splits['meta_test']}")
    
    # Verify all centers exist
    all_centers = (meta_splits['meta_train'] + 
                   meta_splits['meta_val'] + 
                   meta_splits['meta_test'])
    
    for center in all_centers:
        if center not in registry.centers:
            print(f"⚠️  Warning: {center} not found in registry!")
    
    # Count samples in each split
    print("\nSample Distribution:")
    for split_name, centers in meta_splits.items():
        total = sum(len(registry.get_center_data(c)) for c in centers 
                   if c in registry.centers)
        print(f"  {split_name}: {total} images across {len(centers)} center(s)")
    
    # Save splits
    splits_path = config.OUTPUT_ROOT / 'meta_splits.json'
    with open(splits_path, 'w') as f:
        json.dump(meta_splits, f, indent=2)
    
    print(f"\n✅ Meta-splits saved to: {splits_path}")
    
    return meta_splits


def create_train_val_splits(registry: DatasetRegistry, val_ratio: float = 0.2):
    """Create train/val splits for baseline training"""
    print("\n" + "="*70)
    print("CREATING TRAIN/VAL SPLITS FOR BASELINE")
    print("="*70)
    
    train_val_splits = {}
    
    for center in registry.centers.keys():
        data_pairs = registry.get_center_data(center)
        train_pairs, val_pairs = split_train_val(data_pairs, val_ratio, config.SEED)
        
        train_val_splits[center] = {
            'train': [pair['image_name'] for pair in train_pairs],
            'val': [pair['image_name'] for pair in val_pairs]
        }
        
        print(f"\n{center}:")
        print(f"  Train: {len(train_pairs)} images")
        print(f"  Val: {len(val_pairs)} images")
    
    # Save splits
    splits_path = config.OUTPUT_ROOT / 'train_val_splits.json'
    with open(splits_path, 'w') as f:
        json.dump(train_val_splits, f, indent=2)
    
    print(f"\n✅ Train/Val splits saved to: {splits_path}")
    
    return train_val_splits


def visualize_splits(registry: DatasetRegistry, meta_splits: dict):
    """Visualize the meta-learning splits"""
    
    # Prepare data for visualization
    split_data = {
        'Meta-Train': [],
        'Meta-Val': [],
        'Meta-Test': []
    }
    
    for split_name, centers in meta_splits.items():
        for center in centers:
            if center in registry.centers:
                count = len(registry.get_center_data(center))
                split_data[split_name.replace('meta_', 'Meta-').title()].append({
                    'center': center,
                    'count': count
                })
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    for idx, (split_name, color) in enumerate(zip(split_data.keys(), colors)):
        data = split_data[split_name]
        
        if data:
            centers = [d['center'] for d in data]
            counts = [d['count'] for d in data]
            
            axes[idx].bar(range(len(centers)), counts, color=color, alpha=0.7)
            axes[idx].set_xticks(range(len(centers)))
            axes[idx].set_xticklabels(centers, rotation=45, ha='right')
            axes[idx].set_ylabel('Number of Images')
            axes[idx].set_title(f'{split_name}\n({sum(counts)} total images)', 
                              fontweight='bold')
            axes[idx].grid(axis='y', alpha=0.3)
            
            # Add value labels
            for i, count in enumerate(counts):
                axes[idx].text(i, count + 5, str(count), 
                             ha='center', va='bottom', fontweight='bold')
        else:
            axes[idx].text(0.5, 0.5, 'No data', 
                         ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].set_title(split_name, fontweight='bold')
    
    plt.tight_layout()
    save_path = config.VIS_DIR / 'meta_splits_visualization.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Split visualization saved to: {save_path}")
    plt.show()


def verify_data_integrity(registry: DatasetRegistry):
    """Verify that all images and masks can be loaded"""
    print("\n" + "="*70)
    print("VERIFYING DATA INTEGRITY")
    print("="*70)
    
    import cv2
    
    total_checked = 0
    corrupted_images = []
    corrupted_masks = []
    
    for center in registry.centers.keys():
        data_pairs = registry.get_center_data(center)
        
        print(f"\nChecking {center}...")
        
        for pair in data_pairs:
            total_checked += 1
            
            # Check image
            img = cv2.imread(pair['image'])
            if img is None:
                corrupted_images.append(pair['image'])
            
            # Check mask
            mask = cv2.imread(pair['mask'], cv2.IMREAD_GRAYSCALE)
            if mask is None:
                corrupted_masks.append(pair['mask'])
    
    print(f"\n✅ Checked {total_checked} image-mask pairs")
    
    if corrupted_images:
        print(f"⚠️  Found {len(corrupted_images)} corrupted images")
    if corrupted_masks:
        print(f"⚠️  Found {len(corrupted_masks)} corrupted masks")
    
    if not corrupted_images and not corrupted_masks:
        print("✅ All data files are valid!")
    
    return corrupted_images, corrupted_masks


def main():
    """Main data preparation function"""
    print("\n" + "="*70)
    print("DATA PREPARATION FOR META-LEARNING")
    print("="*70)
    
    # Load registry
    registry_path = config.OUTPUT_ROOT / 'dataset_registry.json'
    
    if not registry_path.exists():
        print(f"❌ Registry not found at {registry_path}")
        print("Please run 01_explore_dataset.py first!")
        return
    
    registry = DatasetRegistry(config.DATA_ROOT)
    registry.load(str(registry_path))
    
    # Step 1: Verify data integrity
    corrupted_images, corrupted_masks = verify_data_integrity(registry)
    
    # Step 2: Create meta-learning splits
    meta_splits = create_meta_splits(registry)
    
    # Step 3: Create train/val splits for baseline
    train_val_splits = create_train_val_splits(registry, val_ratio=0.2)
    
    # Step 4: Visualize splits
    visualize_splits(registry, meta_splits)
    
    # Step 5: Print final summary
    print("\n" + "="*70)
    print("DATA PREPARATION SUMMARY")
    print("="*70)
    
    print("\nFiles created:")
    print(f"  ✅ {config.OUTPUT_ROOT / 'meta_splits.json'}")
    print(f"  ✅ {config.OUTPUT_ROOT / 'train_val_splits.json'}")
    print(f"  ✅ {config.VIS_DIR / 'meta_splits_visualization.png'}")
    
    print("\nNext steps:")
    print("  1. Run 03_train_baseline.py to train baseline model")
    print("  2. Run 04_train_maml.py to train meta-learning model")
    
    print("\n✅ Data preparation complete!")


if __name__ == "__main__":
    main()
