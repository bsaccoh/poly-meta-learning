"""
Check dataset folder structure
"""

from pathlib import Path
import os

data_root = Path("data")

print("="*70)
print("CHECKING DATA FOLDER STRUCTURE")
print("="*70)

if not data_root.exists():
    print(f"❌ Data folder not found at: {data_root.absolute()}")
    print("\nPlease create the 'data' folder and add your datasets.")
    exit()

print(f"\n📁 Data root: {data_root.absolute()}\n")

# Expected centers
expected_centers = [
    'CVC-300',
    'CVC-ClinicDB', 
    'CVC-ColonDB',
    'ETIS-LaribPolypDB',
    'Kvasir',
    'test',
    'TrainDataset'
]

found_centers = []
missing_centers = []

for center in expected_centers:
    center_path = data_root / center
    if center_path.exists():
        found_centers.append(center)
        print(f"✅ {center}")
        
        # List subdirectories
        subdirs = [d.name for d in center_path.iterdir() if d.is_dir()]
        if subdirs:
            for subdir in subdirs:
                file_count = len(list((center_path / subdir).glob('*')))
                print(f"   └── {subdir}/ ({file_count} files)")
        else:
            files = list(center_path.glob('*'))
            print(f"   └── {len(files)} files directly in folder")
    else:
        missing_centers.append(center)
        print(f"❌ {center} - NOT FOUND")

print("\n" + "="*70)
print(f"Found: {len(found_centers)}/{len(expected_centers)} datasets")

if missing_centers:
    print(f"\nMissing datasets: {', '.join(missing_centers)}")
    print("\nNote: This is OK if you don't have all datasets.")

print("\n✅ Data structure check complete!")