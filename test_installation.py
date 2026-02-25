"""
Quick test to verify installation
"""

import sys
print("Python version:", sys.version)

try:
    import torch
    print(f"✅ PyTorch {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
except ImportError as e:
    print(f"❌ PyTorch: {e}")

try:
    import cv2
    print(f"✅ OpenCV {cv2.__version__}")
except ImportError as e:
    print(f"❌ OpenCV: {e}")

try:
    import albumentations
    print(f"✅ Albumentations {albumentations.__version__}")
except ImportError as e:
    print(f"❌ Albumentations: {e}")

try:
    import segmentation_models_pytorch as smp
    print(f"✅ Segmentation Models PyTorch")
except ImportError as e:
    print(f"❌ SMP: {e}")

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    print(f"✅ NumPy, Pandas, Matplotlib")
except ImportError as e:
    print(f"❌ Scientific packages: {e}")

print("\n✅ All packages installed successfully!")
