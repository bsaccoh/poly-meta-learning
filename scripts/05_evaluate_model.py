"""
Script 5: Comprehensive model evaluation
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import json
import pandas as pd

from config.config import config
from utils.dataset import DatasetRegistry, PolypDataset
from utils.metrics import compute_all_metrics
from utils.visualization import visualize_batch, visualize_overlay
from models.segmentation_model import SegmentationModel
from models.maml import MAML


def load_model(checkpoint_path: Path, device: str):
    """Load trained model from checkpoint"""
    model = SegmentationModel(
        encoder_name=config.ENCODER_NAME,
        encoder_weights=None,
        in_channels=config.IN_CHANNELS,
        classes=config.NUM_CLASSES
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def evaluate_center_detailed(model: nn.Module, center_data: list, 
                             center_name: str, device: str, 
                             n_support: int = 0):
    """
    Detailed evaluation on a specific center
    
    Args:
        model: Model to evaluate
        center_data: List of data pairs
        center_name: Name of the center
        device: Device to run on
        n_support: Number of support samples for adaptation (0 = no adaptation)
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING ON {center_name}")
    print(f"{'='*70}")
    
    # Split data
    if n_support > 0:
        np.random.shuffle(center_data)
        support_pairs = center_data[:n_support]
        test_pairs = center_data[n_support:]
        
        # Adapt model
        support_dataset = PolypDataset(support_pairs, image_size=config.IMAGE_SIZE, augment=False)
        support_loader = DataLoader(support_dataset, batch_size=min(n_support, 4), shuffle=False)
        
        maml = MAML(model, inner_lr=config.INNER_LR, inner_steps=config.INNER_STEPS, device=device)
        maml.adapt(support_loader, steps=config.INNER_STEPS)
        
        print(f"Adapted with {n_support} support samples")
    else:
        test_pairs = center_data
        print("No adaptation (zero-shot)")
    
    # Create test dataset
    test_dataset = PolypDataset(test_pairs, image_size=config.IMAGE_SIZE, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    # Evaluate
    all_metrics = []
    all_predictions = []
    all_masks = []
    all_images = []
    
    model.eval()
    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            predictions = model(images)
            pred_probs = torch.sigmoid(predictions)
            
            # Compute metrics for each sample
            for i in range(images.shape[0]):
                metrics = compute_all_metrics(
                    pred_probs[i:i+1], 
                    masks[i:i+1]
                )
                all_metrics.append(metrics)
            
            # Store for visualization
            all_predictions.append(pred_probs.cpu())
            all_masks.append(masks.cpu())
            all_images.append(images.cpu())
    
    # Aggregate metrics
    metrics_df = pd.DataFrame(all_metrics)
    
    print(f"\nResults on {len(test_pairs)} test samples:")
    print(f"  Dice:      {metrics_df['dice'].mean():.4f} ± {metrics_df['dice'].std():.4f}")
    print(f"  IoU:       {metrics_df['iou'].mean():.4f} ± {metrics_df['iou'].std():.4f}")
    print(f"  Precision: {metrics_df['precision'].mean():.4f} ± {metrics_df['precision'].std():.4f}")
    print(f"  Recall:    {metrics_df['recall'].mean():.4f} ± {metrics_df['recall'].std():.4f}")
    print(f"  F1:        {metrics_df['f1'].mean():.4f} ± {metrics_df['f1'].std():.4f}")
    
    # Visualize best and worst predictions
    best_idx = metrics_df['dice'].idxmax()
    worst_idx = metrics_df['dice'].idxmin()
    
    print(f"\nBest prediction - Dice: {metrics_df.loc[best_idx, 'dice']:.4f}")
    print(f"Worst prediction - Dice: {metrics_df.loc[worst_idx, 'dice']:.4f}")
    
    # Concatenate all tensors
    all_images = torch.cat(all_images, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    all_predictions = torch.cat(all_predictions, dim=0)
    
    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for idx, (row_idx, title_prefix) in enumerate([(best_idx, 'Best'), (worst_idx, 'Worst')]):
        from utils.visualization import denormalize_image
        
        img = denormalize_image(all_images[row_idx])
        mask = all_masks[row_idx, 0].numpy()
        pred = all_predictions[row_idx, 0].numpy()
        
        # Original image
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title(f'{title_prefix} - Image')
        axes[idx, 0].axis('off')
        
        # Ground truth
        axes[idx, 1].imshow(mask, cmap='gray')
        axes[idx, 1].set_title(f'{title_prefix} - Ground Truth')
        axes[idx, 1].axis('off')
        
        # Prediction
        axes[idx, 2].imshow(pred, cmap='gray')
        dice = metrics_df.loc[row_idx, 'dice']
        axes[idx, 2].set_title(f'{title_prefix} - Prediction (Dice: {dice:.3f})')
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    save_path = config.VIS_DIR / f'{center_name}_evaluation.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Visualization saved to: {save_path}")
    plt.show()
    
    return metrics_df


def create_results_table(all_results: dict):
    """Create a comprehensive results table"""
    
    rows = []
    
    for model_name, centers in all_results.items():
        for center_name, metrics in centers.items():
            row = {
                'Model': model_name,
                'Center': center_name,
                'Dice': f"{metrics['dice']:.4f}",
                'IoU': f"{metrics['iou']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1': f"{metrics['f1']:.4f}"
            }
            rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Print table
    print("\n" + "="*70)
    print("COMPREHENSIVE RESULTS TABLE")
    print("="*70)
    print(df.to_string(index=False))
    
    # Save to CSV
    csv_path = config.OUTPUT_ROOT / 'comprehensive_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Results table saved to: {csv_path}")
    
    return df


def plot_comparison_chart(all_results: dict):
    """Create comparison charts"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = list(all_results.keys())
    centers = list(all_results[models[0]].keys())
    metrics_to_plot = ['dice', 'iou', 'precision', 'recall']
    
    x = np.arange(len(centers))
    width = 0.35
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        
        for i, model in enumerate(models):
            values = [all_results[model][center][metric] for center in centers]
            offset = width * (i - len(models) / 2 + 0.5)
            ax.bar(x + offset, values, width, label=model, alpha=0.8)
        
        ax.set_xlabel('Medical Center')
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'{metric.capitalize()} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(centers, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = config.VIS_DIR / 'comprehensive_comparison.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Comparison chart saved to: {save_path}")
    plt.show()


def main():
    """Main evaluation function"""
    print("\n" + "="*70)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*70)
    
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
    
    # Load models
    print("\nLoading models...")
    
    models_to_evaluate = {}
    
    # MAML model
    maml_path = config.CHECKPOINT_DIR / 'maml_best.pth'
    if maml_path.exists():
        models_to_evaluate['MAML (5-shot)'] = {
            'model': load_model(maml_path, device),
            'n_support': 5
        }
        print(f"✅ Loaded MAML model from {maml_path}")
    
    # Baseline model
    baseline_path = config.CHECKPOINT_DIR / 'baseline_best.pth'
    if baseline_path.exists():
        models_to_evaluate['Baseline (0-shot)'] = {
            'model': load_model(baseline_path, device),
            'n_support': 0
        }
        print(f"✅ Loaded Baseline model from {baseline_path}")
    
    if not models_to_evaluate:
        print("❌ No trained models found! Please train models first.")
        return
    
    # Evaluate on all test centers
    all_results = {}
    
    for model_name, model_info in models_to_evaluate.items():
        print(f"\n{'='*70}")
        print(f"EVALUATING {model_name}")
        print(f"{'='*70}")
        
        all_results[model_name] = {}
        
        for center in meta_splits['meta_test']:
            if center not in registry.centers:
                continue
            
            center_data = registry.get_center_data(center)
            
            metrics_df = evaluate_center_detailed(
                model_info['model'],
                center_data,
                center,
                device,
                n_support=model_info['n_support']
            )
            
            # Store average metrics
            all_results[model_name][center] = {
                'dice': metrics_df['dice'].mean(),
                'iou': metrics_df['iou'].mean(),
                'precision': metrics_df['precision'].mean(),
                'recall': metrics_df['recall'].mean(),
                'f1': metrics_df['f1'].mean()
            }
    
    # Create results table
    results_df = create_results_table(all_results)
    
    # Create comparison charts
    plot_comparison_chart(all_results)
    
    # Save all results
    results_path = config.OUTPUT_ROOT / 'final_evaluation_results.json'
    with open(results_path, 'w') as f:
        json_results = {}
        for model, centers in all_results.items():
            json_results[model] = {}
            for center, metrics in centers.items():
                json_results[model][center] = {
                    k: float(v) for k, v in metrics.items()
                }
        json.dump(json_results, f, indent=2)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)
    print(f"\nResults saved to:")
    print(f"  - {results_path}")
    print(f"  - {config.OUTPUT_ROOT / 'comprehensive_results.csv'}")
    print(f"  - {config.VIS_DIR / 'comprehensive_comparison.png'}")


if __name__ == "__main__":
    main()
