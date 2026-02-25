"""
Register all available datasets
"""

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))

from config.config import config
from utils.dataset import DatasetRegistry

print("="*70)
print("REGISTERING DATASETS")
print("="*70)

registry = DatasetRegistry(config.DATA_ROOT)

# Register each dataset with correct folder structure
datasets_config = {
    'CVC-300': ('images', 'masks'),
    'CVC-ClinicDB': ('images', 'masks'),
    'CVC-ColonDB': ('images', 'masks'),
    'ETIS-LaribPolypDB': ('images', 'masks'),
    'Kvasir': ('images', 'masks'),
    'TrainDataset': ('image', 'mask'),  # Note: singular form
}

total_registered = 0

for center_name, (img_folder, mask_folder) in datasets_config.items():
    center_path = config.DATA_ROOT / center_name
    
    if not center_path.exists():
        print(f"⚠️  {center_name}: Folder not found, skipping...")
        continue
    
    image_dir = center_path / img_folder
    mask_dir = center_path / mask_folder
    
    if image_dir.exists() and mask_dir.exists():
        count = registry.register_center(center_name, image_dir, mask_dir)
        total_registered += count
    else:
        print(f"❌ {center_name}: Could not find {img_folder}/ or {mask_folder}/")

# Save registry
if registry.centers:
    registry_path = config.OUTPUT_ROOT / 'dataset_registry.json'
    registry.save(str(registry_path))
    
    print("\n" + "="*70)
    print("REGISTRATION SUMMARY")
    print("="*70)
    
    print(f"✅ Total centers registered: {len(registry.centers)}")
    print(f"✅ Total image-mask pairs: {total_registered}")
    
    print("\nBreakdown by center:")
    for center, pairs in registry.centers.items():
        print(f"  • {center:25s}: {len(pairs):4d} pairs")
    
    print(f"\n💾 Registry saved to: {registry_path}")
    
    # Generate statistics
    stats = registry.get_statistics()
    print("\nPercentage distribution:")
    for center, stat in stats.items():
        print(f"  • {center:25s}: {stat['percentage']:5.1f}%")
    
else:
    print("\n❌ No datasets were registered!")

print("\n" + "="*70)
print("✅ Dataset registration complete!")
print("="*70)
