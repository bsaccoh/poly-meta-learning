"""
Script 4: Train MAML meta-learning model
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import json
from tqdm import tqdm
import numpy as np

from config.config import config
from utils.dataset import DatasetRegistry, MetaTaskSampler, PolypDataset
from utils.metrics import compute_all_metrics, MetricTracker
from utils.visualization import visualize_batch, plot_center_comparison
from models.segmentation_model import SegmentationModel
from models.maml import MAML


# ============================================================
# META TRAINING
# ============================================================

def meta_train(maml: MAML, task_sampler: MetaTaskSampler,
               num_iterations: int, tasks_per_batch: int):

    writer = SummaryWriter(config.LOG_DIR / 'maml')

    print("\n" + "=" * 70)
    print("META-TRAINING WITH MAML")
    print("=" * 70)

    best_meta_loss = float('inf')
    pbar = tqdm(range(num_iterations), desc='Meta-Training')

    for iteration in pbar:

        # Sample tasks
        task_batch = []

        for _ in range(tasks_per_batch):
            center, support_dataset, query_dataset = task_sampler.sample_task()

            support_loader = DataLoader(
                support_dataset,
                batch_size=config.N_SUPPORT,
                shuffle=True
            )

            query_loader = DataLoader(
                query_dataset,
                batch_size=config.N_QUERY,
                shuffle=False
            )

            task_batch.append((support_loader, query_loader))

        # Meta-update
        meta_loss = maml.meta_train_step(task_batch)

        writer.add_scalar('Meta/loss', meta_loss, iteration)
        pbar.set_postfix({'meta_loss': f"{meta_loss:.4f}"})

        if (iteration + 1) % 100 == 0:
            print(f"\nIteration {iteration + 1}/{num_iterations}")
            print(f"Meta-Loss: {meta_loss:.4f}")

        if (iteration + 1) % 500 == 0:
            checkpoint_path = config.CHECKPOINT_DIR / f'maml_iter_{iteration+1}.pth'
            maml.save_checkpoint(checkpoint_path, iteration, meta_loss)

        if meta_loss < best_meta_loss:
            best_meta_loss = meta_loss
            checkpoint_path = config.CHECKPOINT_DIR / 'maml_best.pth'
            maml.save_checkpoint(checkpoint_path, iteration, meta_loss)

    writer.close()

    print(f"\n✅ Meta-training complete! Best meta-loss: {best_meta_loss:.4f}")


# ============================================================
# EVALUATION ON SINGLE CENTER
# ============================================================

def evaluate_on_center(model: nn.Module,
                       center_data: list,
                       n_support: int,
                       device: str):

    np.random.shuffle(center_data)

    support_pairs = center_data[:n_support]
    test_pairs = center_data[n_support:]

    support_dataset = PolypDataset(
        support_pairs,
        image_size=config.IMAGE_SIZE,
        augment=False
    )

    test_dataset = PolypDataset(
        test_pairs,
        image_size=config.IMAGE_SIZE,
        augment=False
    )

    support_loader = DataLoader(
        support_dataset,
        batch_size=max(1, min(n_support, 4)),
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False
    )

    maml = MAML(
        model,
        inner_lr=config.INNER_LR,
        inner_steps=config.INNER_STEPS,
        device=device
    )

    # Only adapt if support samples exist
    if n_support > 0:
        maml.adapt(support_loader, steps=config.INNER_STEPS)

    model.eval()
    metric_tracker = MetricTracker()

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            predictions = model(images)
            pred_probs = torch.sigmoid(predictions)

            metrics = compute_all_metrics(pred_probs, masks)
            metric_tracker.update(metrics)

    return metric_tracker.get_average()


# ============================================================
# META TEST EVALUATION
# ============================================================

def evaluate_meta_test(model: nn.Module,
                       registry: DatasetRegistry,
                       meta_test_centers: list,
                       device: str):

    print("\n" + "=" * 70)
    print("EVALUATING ON META-TEST CENTERS")
    print("=" * 70)

    support_shots = [1, 5, 10, 20]
    results = {}

    for center in meta_test_centers:

        if center not in registry.centers:
            print(f"⚠️  {center} not found in registry")
            continue

        center_data = registry.get_center_data(center)

        if len(center_data) < max(support_shots) + 50:
            print(f"⚠️  {center} has insufficient data")
            continue

        print(f"\n{center}:")
        results[center] = {}

        for n_support in support_shots:
            print(f"  {n_support}-shot adaptation...")

            metrics_list = []

            for _ in range(3):
                metrics = evaluate_on_center(
                    model,
                    center_data.copy(),
                    n_support,
                    device
                )
                metrics_list.append(metrics)

            avg_metrics = {}

            for key in metrics_list[0].keys():
                avg = np.mean([m[key] for m in metrics_list])
                std = np.std([m[key] for m in metrics_list])
                avg_metrics[key] = avg
                avg_metrics[f"{key}_std"] = std

            results[center][f"{n_support}-shot"] = avg_metrics

            print(f"    Dice: {avg_metrics['dice']:.4f} ± {avg_metrics['dice_std']:.4f}")
            print(f"    IoU:  {avg_metrics['iou']:.4f} ± {avg_metrics['iou_std']:.4f}")

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("MAML META-LEARNING TRAINING")
    print("=" * 70)

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    registry_path = config.OUTPUT_ROOT / 'dataset_registry.json'
    registry = DatasetRegistry(config.DATA_ROOT)
    registry.load(str(registry_path))

    with open(config.OUTPUT_ROOT / 'meta_splits.json', 'r') as f:
        meta_splits = json.load(f)

    model = SegmentationModel(
        encoder_name=config.ENCODER_NAME,
        encoder_weights=config.ENCODER_WEIGHTS,
        in_channels=config.IN_CHANNELS,
        classes=config.NUM_CLASSES
    ).to(device)

    maml = MAML(
        model,
        inner_lr=config.INNER_LR,
        outer_lr=config.OUTER_LR,
        inner_steps=config.INNER_STEPS,
        device=device
    )

    task_sampler = MetaTaskSampler(
        registry,
        centers=meta_splits['meta_train'],
        n_support=config.N_SUPPORT,
        n_query=config.N_QUERY,
        image_size=config.IMAGE_SIZE
    )

    meta_train(
        maml,
        task_sampler,
        num_iterations=config.META_ITERATIONS,
        tasks_per_batch=config.META_BATCH_SIZE
    )

    print("\nEvaluating on meta-test centers...")

    test_results = evaluate_meta_test(
        model,
        registry,
        meta_splits['meta_test'],
        device
    )

    results_path = config.OUTPUT_ROOT / 'maml_test_results.json'

    with open(results_path, 'w') as f:
        json_results = {
            center: {
                shot: {k: float(v) for k, v in metrics.items()}
                for shot, metrics in shots.items()
            }
            for center, shots in test_results.items()
        }
        json.dump(json_results, f, indent=2)

    print(f"\n✅ Results saved to: {results_path}")

    print("\n" + "=" * 70)
    print("MAML TRAINING AND EVALUATION COMPLETE!")
    print("=" * 70)
    print(f"\nBest model: {config.CHECKPOINT_DIR / 'maml_best.pth'}")
    print(f"Test results: {results_path}")
    print(f"Visualizations: {config.VIS_DIR}")


if __name__ == "__main__":
    main()