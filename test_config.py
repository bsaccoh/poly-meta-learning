"""
Test configuration import
"""

try:
    from config.config import config
    
    print("✅ Config imported successfully!")
    print(f"\nConfiguration:")
    print(f"  Project root: {config.PROJECT_ROOT}")
    print(f"  Data root: {config.DATA_ROOT}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Image size: {config.IMAGE_SIZE}")
    print(f"  Epochs: {config.NUM_EPOCHS}")
    print(f"  Device: {config.DEVICE}")
    print(f"\nMeta-train centers: {config.META_TRAIN_CENTERS}")
    print(f"Meta-val centers: {config.META_VAL_CENTERS}")
    print(f"Meta-test centers: {config.META_TEST_CENTERS}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
