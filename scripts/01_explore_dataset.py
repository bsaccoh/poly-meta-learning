"""
Script 1: Explore and analyze the polyp dataset
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from config.config import config
from utils.dataset import DatasetRegistry
import pandas as pd


def explore_folder_structure():
    """Explore the folder structure of all datasets"""
    print("="*70)
    print("EXPLORING DATASET FOLDER STRUCTURE")
    print("="*70)
    
    for center in config.CENTERS:
        center_path = config.DATA_ROOT / center
        
        if not center_path.exists():
            print(f"\n⚠️  {center}: NOT FOUND")
            continue
        
        print(f"\n📁 {center}:")
        print(f"   Path: {center_path}")
        
        # List all subdirectories and files
        for item in sorted(center_path.iterdir()):
            if item.is_dir():
                file_count = len(list(item.glob('*')))
                print(f"   ├── {item.name}/ ({file_count} files)")
            else:
                print(f"   ├── {item.name}")


def analyze_image_properties(registry: DatasetRegistry):
    """Analyze image properties for each center"""
    print("\n" + "="*70)
    print("ANALYZING IMAGE PROPERTIES")
    print("="*70)
    
    stats_list = []
    
    for center in registry.centers.keys():
        data_pairs = registry.get_center_data(center)
        
        if not data_pairs:
            continue
        
        # Sample images to analyze
        sample_size = min(50, len(data_pairs))
        samples = np.random.choice(len(data_pairs), sample_size, replace=False)
        
        heights = []
        widths = []
        
        for idx in samples:
            img_path = data_pairs[idx]['image']
            img = cv2.imread(img_path)
            if img is not None:
                h, w = img.shape[:2]
                heights.append(h)
                widths.append(w)
        
        if heights:
            stats = {
                'Center': center,
                'Count': len(data_pairs),
                'Mean Height': int(np.mean(heights)),
                'Mean Width': int(np.mean(widths)),
                'Min Height': int(np.min(heights)),
                'Max Height': int(np.max(heights)),
                'Min Width': int(np.min(widths)),
                'Max Width': int(np.max(widths))
            }
            stats_list.append(stats)
    
    # Create DataFrame
    df = pd.DataFrame(stats_list)
    print("\n" + df.to_string(index=False))
    
    return df


def visualize_samples(registry: DatasetRegistry, num_samples: int = 3):
    """Visualize sample images from each center"""
    print("\n" + "="*70)
    print("VISUALIZING SAMPLES FROM EACH CENTER")
    print("="*70)
    
    centers = list(registry.centers.keys())
    
    fig, axes = plt.subplots(len(centers), num_samples * 2, 
                             figsize=(4 * num_samples, 3 * len(centers)))
    
    if len(centers) == 1:
        axes = axes.reshape(1, -1)
    
    for i, center in enumerate(centers):
        data_pairs = registry.get_center_data(center)
        
        # Randomly sample
        sample_indices = np.random.choice(
            len(data_pairs), 
            min(num_samples, len(data_pairs)), 
            replace=False
        )
        
        for j, idx in enumerate(sample_indices):
            pair = data_pairs[idx]
            
            # Load image
            img = cv2.imread(pair['image'])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Load mask
            mask = cv2.imread(pair['mask'], cv2.IMREAD_GRAYSCALE)
            
            # Plot image
            ax_img = axes[i, j * 2]
            ax_img.imshow(img)
            if j == 0:
                ax_img.set_ylabel(center, fontsize=10, fontweight='bold')
            ax_img.set_title(f'Image {j+1}', fontsize=9)
            ax_img.axis('off')
            
            # Plot mask
            ax_mask = axes[i, j * 2 + 1]
            ax_mask.imshow(mask, cmap='gray')
            ax_mask.set_title(f'Mask {j+1}', fontsize=9)
            ax_mask.axis('off')
    
    plt.tight_layout()
    save_path = config.VIS_DIR / 'dataset_samples.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Visualization saved to: {save_path}")
    plt.show()


def plot_distribution(registry: DatasetRegistry):
    """Plot distribution of samples across centers"""
    stats = registry.get_statistics()
    
    centers = list(stats.keys())
    counts = [stats[c]['count'] for c in centers]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    ax1.bar(centers, counts, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Medical Center', fontsize=12)
    ax1.set_ylabel('Number of Images', fontsize=12)
    ax1.set_title('Dataset Distribution Across Centers', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (center, count) in enumerate(zip(centers, counts)):
        ax1.text(i, count + 10, str(count), ha='center', va='bottom', fontweight='bold')
    
    # Pie chart
    ax2.pie(counts, labels=centers, autopct='%1.1f%%', startangle=90, 
            colors=plt.cm.Set3.colors)
    ax2.set_title('Percentage Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_path = config.VIS_DIR / 'dataset_distribution.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Distribution plot saved to: {save_path}")
    plt.show()


def main():
    """Main exploration function"""
    print("\n" + "="*70)
    print("POLYP DATASET EXPLORATION")
    print("="*70)
    
    # Step 1: Explore folder structure
    explore_folder_structure()
    
    # Step 2: Create and register datasets
    print("\n" + "="*70)
    print("REGISTERING DATASETS")
    print("="*70)
    
    registry = DatasetRegistry(config.DATA_ROOT)
    
    # Auto-register all centers
    registry.auto_register_all()
    
    # If auto-registration doesn't work, manually register
    # Example for manual registration (uncomment and adjust as needed):
    """
    registry.register_center(
        'CVC-ClinicDB',
        config.DATA_ROOT / 'CVC-ClinicDB' / 'Original',
        config.DATA_ROOT / 'CVC-ClinicDB' / 'Ground Truth'
    )
    
    registry.register_center(
        'Kvasir',
        config.DATA_ROOT / 'Kvasir' / 'images',
        config.DATA_ROOT / 'Kvasir' / 'masks'
    )
    
    # Add other centers similarly...
    """
    
    # Save registry
    registry_path = config.OUTPUT_ROOT / 'dataset_registry.json'
    registry.save(str(registry_path))
    
    # Step 3: Analyze image properties
    stats_df = analyze_image_properties(registry)
    stats_df.to_csv(config.OUTPUT_ROOT / 'dataset_statistics.csv', index=False)
    
    # Step 4: Visualize samples
    visualize_samples(registry, num_samples=3)
    
    # Step 5: Plot distribution
    plot_distribution(registry)
    
    # Step 6: Print summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    total_images = sum(len(pairs) for pairs in registry.centers.values())
    print(f"Total Centers: {len(registry.centers)}")
    print(f"Total Images: {total_images}")
    print(f"\nRegistry saved to: {registry_path}")
    print(f"Statistics saved to: {config.OUTPUT_ROOT / 'dataset_statistics.csv'}")
    print("\n✅ Dataset exploration complete!")


if __name__ == "__main__":
    main()
