"""
Dataset utilities for polyp segmentation
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json
import pandas as pd
from typing import List, Dict, Tuple, Optional


class DatasetRegistry:
    """Organize and register all polyp datasets"""
    
    def __init__(self, root_path: Path):
        self.root_path = Path(root_path)
        self.centers = {}
        
    def register_center(self, center_name: str, image_dir: Path, 
                       mask_dir: Path, image_ext: List[str] = None,
                       mask_ext: List[str] = None):
        """
        Register a center with its image and mask directories
        
        Args:
            center_name: Name of the medical center
            image_dir: Directory containing images
            mask_dir: Directory containing masks
            image_ext: List of image extensions to look for
            mask_ext: List of mask extensions to look for
        """
        if image_ext is None:
            image_ext = ['.png', '.jpg', '.bmp', '.jpeg']
        if mask_ext is None:
            mask_ext = ['.png', '.bmp', '.tif', '.jpg']
        
        # Get all image files
        image_files = []
        for ext in image_ext:
            image_files.extend(list(image_dir.glob(f'*{ext}')))
        
        image_files = sorted(image_files)
        
        pairs = []
        missing_masks = []
        
        for img_path in image_files:
            # Find corresponding mask
            mask_path = None
            
            # Try different mask naming conventions
            for ext in mask_ext:
                candidates = [
                    mask_dir / f"{img_path.stem}{ext}",
                    mask_dir / img_path.name,
                    mask_dir / f"{img_path.stem}_mask{ext}",
                ]
                
                for candidate in candidates:
                    if candidate.exists():
                        mask_path = candidate
                        break
                
                if mask_path:
                    break
            
            if mask_path and mask_path.exists():
                pairs.append({
                    'image': str(img_path),
                    'mask': str(mask_path),
                    'center': center_name,
                    'image_name': img_path.name
                })
            else:
                missing_masks.append(img_path.name)
        
        self.centers[center_name] = pairs
        
        print(f"✅ Registered {center_name}:")
        print(f"   - Found {len(image_files)} images")
        print(f"   - Matched {len(pairs)} image-mask pairs")
        if missing_masks:
            print(f"   ⚠️  Missing masks for {len(missing_masks)} images")
        
        return len(pairs)
    
    def auto_register_all(self, common_structures: List[Dict] = None):
        """
        Automatically register all centers with common folder structures
        
        Args:
            common_structures: List of dicts with 'image_folder' and 'mask_folder' keys
        """
        if common_structures is None:
            # Common folder naming patterns
            common_structures = [
                {'image': 'images', 'mask': 'masks'},
                {'image': 'Original', 'mask': 'Ground Truth'},
                {'image': 'image', 'mask': 'mask'},
                {'image': 'Images', 'mask': 'Masks'},
                {'image': 'images', 'mask': 'GT'},
            ]
        
        for center_dir in self.root_path.iterdir():
            if not center_dir.is_dir():
                continue
            
            center_name = center_dir.name
            
            # Skip if already registered
            if center_name in self.centers:
                continue
            
            # Try to find image and mask directories
            for structure in common_structures:
                image_dir = center_dir / structure['image']
                mask_dir = center_dir / structure['mask']
                
                if image_dir.exists() and mask_dir.exists():
                    self.register_center(center_name, image_dir, mask_dir)
                    break
    
    def get_dataframe(self) -> pd.DataFrame:
        """Convert registry to pandas DataFrame"""
        all_data = []
        for center, pairs in self.centers.items():
            all_data.extend(pairs)
        return pd.DataFrame(all_data)
    
    def get_center_data(self, center_name: str) -> List[Dict]:
        """Get all data pairs for a specific center"""
        return self.centers.get(center_name, [])
    
    def save(self, filepath: str = 'dataset_registry.json'):
        """Save registry to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.centers, f, indent=2)
        print(f"💾 Registry saved to {filepath}")
    
    def load(self, filepath: str = 'dataset_registry.json'):
        """Load registry from JSON file"""
        with open(filepath, 'r') as f:
            self.centers = json.load(f)
        print(f"📂 Registry loaded from {filepath}")
        
        # Print summary
        total = sum(len(pairs) for pairs in self.centers.values())
        print(f"   Total: {total} image-mask pairs across {len(self.centers)} centers")
    
    def get_statistics(self) -> Dict:
        """Get statistics about the dataset"""
        stats = {}
        for center, pairs in self.centers.items():
            stats[center] = {
                'count': len(pairs),
                'percentage': len(pairs) / sum(len(p) for p in self.centers.values()) * 100
            }
        return stats


class PolypDataset(Dataset):
    """PyTorch Dataset for polyp segmentation"""
    
    def __init__(self, data_pairs: List[Dict], transform=None, 
                 image_size: int = 256, augment: bool = True):
        """
        Args:
            data_pairs: List of dicts with 'image' and 'mask' paths
            transform: Custom albumentations transform
            image_size: Target image size
            augment: Whether to apply data augmentation
        """
        self.data_pairs = data_pairs
        self.image_size = image_size
        
        if transform is None:
            if augment:
                self.transform = self._get_train_transform()
            else:
                self.transform = self._get_val_transform()
        else:
            self.transform = transform
    
    def _get_train_transform(self):
        """Get training augmentation pipeline"""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, 
                scale_limit=0.1, 
                rotate_limit=45, 
                p=0.5
            ),
            A.OneOf([
                A.RandomBrightnessContrast(p=1),
                A.RandomGamma(p=1),
            ], p=0.5),
            A.OneOf([
                A.GaussNoise(p=1),
                A.GaussianBlur(p=1),
            ], p=0.3),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def _get_val_transform(self):
        """Get validation transform (no augmentation)"""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def __len__(self):
        return len(self.data_pairs)
    
    def __getitem__(self, idx):
        pair = self.data_pairs[idx]
        
        # Load image
        image = cv2.imread(pair['image'])
        if image is None:
            raise ValueError(f"Failed to load image: {pair['image']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask = cv2.imread(pair['mask'], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask: {pair['mask']}")
        
        # Ensure mask is binary
        mask = (mask > 127).astype(np.uint8) * 255
        
        # Apply transformations
        transformed = self.transform(image=image, mask=mask)
        image = transformed['image']
        mask = transformed['mask']
        
        # Ensure mask has channel dimension and is float [0, 1]
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)
        mask = mask.float() / 255.0
        
        return image, mask


class MetaTaskSampler:
    """Sampler for meta-learning tasks"""
    
    def __init__(self, registry: DatasetRegistry, centers: List[str],
                 n_support: int = 5, n_query: int = 10, 
                 image_size: int = 256):
        """
        Args:
            registry: DatasetRegistry object
            centers: List of center names to sample from
            n_support: Number of support samples per task
            n_query: Number of query samples per task
            image_size: Image size for datasets
        """
        self.registry = registry
        self.centers = centers
        self.n_support = n_support
        self.n_query = n_query
        self.image_size = image_size
        
        # Create datasets for each center
        self.datasets = {}
        for center in centers:
            data_pairs = registry.get_center_data(center)
            if len(data_pairs) >= (n_support + n_query):
                self.datasets[center] = data_pairs
            else:
                print(f"⚠️  Skipping {center}: only {len(data_pairs)} samples")
        
        if not self.datasets:
            raise ValueError("No valid centers with enough samples!")
        
        self.valid_centers = list(self.datasets.keys())
        print(f"MetaTaskSampler initialized with {len(self.valid_centers)} centers")
    
    def sample_task(self) -> Tuple[str, Dataset, Dataset]:
        """
        Sample a meta-learning task
        
        Returns:
            center_name: Name of the sampled center
            support_dataset: Dataset with support samples
            query_dataset: Dataset with query samples
        """
        # Randomly select a center
        center = np.random.choice(self.valid_centers)
        data_pairs = self.datasets[center]
        
        # Randomly sample support and query indices
        indices = np.random.permutation(len(data_pairs))
        support_indices = indices[:self.n_support]
        query_indices = indices[self.n_support:self.n_support + self.n_query]
        
        # Create support and query datasets
        support_pairs = [data_pairs[i] for i in support_indices]
        query_pairs = [data_pairs[i] for i in query_indices]
        
        support_dataset = PolypDataset(
            support_pairs, 
            image_size=self.image_size,
            augment=True
        )
        query_dataset = PolypDataset(
            query_pairs,
            image_size=self.image_size,
            augment=True
        )
        
        return center, support_dataset, query_dataset
    
    def sample_batch(self, batch_size: int) -> List[Tuple]:
        """
        Sample a batch of tasks
        
        Args:
            batch_size: Number of tasks to sample
            
        Returns:
            List of (center_name, support_dataset, query_dataset) tuples
        """
        return [self.sample_task() for _ in range(batch_size)]


def split_train_val(data_pairs: List[Dict], val_ratio: float = 0.2, 
                    seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """
    Split data pairs into train and validation sets
    
    Args:
        data_pairs: List of data pair dictionaries
        val_ratio: Ratio of validation data
        seed: Random seed
        
    Returns:
        train_pairs, val_pairs
    """
    np.random.seed(seed)
    indices = np.random.permutation(len(data_pairs))
    split_idx = int(len(data_pairs) * (1 - val_ratio))
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_pairs = [data_pairs[i] for i in train_indices]
    val_pairs = [data_pairs[i] for i in val_indices]
    
    return train_pairs, val_pairs
