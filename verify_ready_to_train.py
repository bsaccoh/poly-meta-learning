"""
Verify everything is ready for training
"""

from pathlib import Path
import json

print("="*70)
print("VERIFYING TRAINING READINESS")
print("="*70)

checks = []

# Check 1: Registry exists
registry_path = Path("outputs/dataset_registry.json")
if registry_path.exists():
    with open(registry_path, 'r') as f:
        registry = json.load(f)
    total_pairs = sum(len(pairs) for pairs in registry.values())
    print(f"✅ Dataset registry: {len(registry)} centers, {total_pairs} pairs")
    checks.append(True)
else:
    print(f"❌ Dataset registry not found")
    checks.append(False)

# Check 2: Meta splits exist
meta_splits_path = Path("outputs/meta_splits.json")
if meta_splits_path.exists():
    with open(meta_splits_path, 'r') as f:
        meta_splits = json.load(f)
    print(f"✅ Meta splits created:")
    print(f"   - Meta-train: {meta_splits['meta_train']}")
    print(f"   - Meta-val: {meta_splits['meta_val']}")
    print(f"   - Meta-test: {meta_splits['meta_test']}")
    checks.append(True)
else:
    print(f"❌ Meta splits not found")
    checks.append(False)

# Check 3: Train/val splits exist
train_val_path = Path("outputs/train_val_splits.json")
if train_val_path.exists():
    print(f"✅ Train/val splits created")
    checks.append(True)
else:
    print(f"❌ Train/val splits not found")
    checks.append(False)

# Check 4: Output directories exist
dirs_to_check = [
    "outputs/checkpoints",
    "outputs/logs",
    "outputs/visualizations"
]

all_dirs_exist = all(Path(d).exists() for d in dirs_to_check)
if all_dirs_exist:
    print(f"✅ Output directories ready")
    checks.append(True)
else:
    print(f"❌ Some output directories missing")
    checks.append(False)

# Check 5: Test imports
print("\nTesting imports...")
try:
    import torch
    import cv2
    from models.segmentation_model import SegmentationModel
    from utils.dataset import PolypDataset
    print(f"✅ All imports successful")
    checks.append(True)
except ImportError as e:
    print(f"❌ Import error: {e}")
    checks.append(False)

print("\n" + "="*70)
if all(checks):
    print("✅ ALL CHECKS PASSED - READY TO TRAIN!")
    print("="*70)
    print("\nNext steps:")
    print("1. For quick test (10 epochs):")
    print("   - Edit config/config.py: NUM_EPOCHS = 10")
    print("   - Run: python scripts/03_train_baseline.py")
    print("\n2. For full training:")
    print("   - Run: python scripts/03_train_baseline.py")
    print("\n3. Monitor training:")
    print("   - Run in new terminal: tensorboard --logdir outputs/logs")
else:
    print("❌ SOME CHECKS FAILED")
    print("="*70)
    print("\nPlease fix the issues above before training.")
