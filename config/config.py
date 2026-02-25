"""
Configuration file for polyp segmentation meta-learning
"""

from pathlib import Path
from dataclasses import dataclass


@dataclass
class Config:
    """Configuration class"""
    
    # Paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_ROOT: Path = PROJECT_ROOT / 'data'
    OUTPUT_ROOT: Path = PROJECT_ROOT / 'outputs'
    CHECKPOINT_DIR: Path = OUTPUT_ROOT / 'checkpoints'
    LOG_DIR: Path = OUTPUT_ROOT / 'logs'
    VIS_DIR: Path = OUTPUT_ROOT / 'visualizations'
    
    # Dataset centers
    CENTERS: list = None
    META_TRAIN_CENTERS: list = None
    META_VAL_CENTERS: list = None
    META_TEST_CENTERS: list = None
    
    # Model parameters
    ENCODER_NAME: str = 'resnet34'
    ENCODER_WEIGHTS: str = 'imagenet'
    IN_CHANNELS: int = 3
    NUM_CLASSES: int = 1
    
    # Training parameters
    BATCH_SIZE: int = 4  # Reduced for CPU
    IMAGE_SIZE: int = 224  # Reduced for CPU
    NUM_EPOCHS: int = 50  # Quick test, change to 100 for full training
    LEARNING_RATE: float = 0.001
    WEIGHT_DECAY: float = 1e-4
    
    # Meta-learning parameters
    N_SUPPORT: int = 5
    N_QUERY: int = 10
    INNER_LR: float = 0.01
    OUTER_LR: float = 0.001
    INNER_STEPS: int = 5
    META_BATCH_SIZE: int = 4
    META_ITERATIONS: int = 10000
    
    # Other settings
    DEVICE: str = 'cpu'  # Change to 'cuda' if GPU available
    SEED: int = 42
    NUM_WORKERS: int = 0  # Set to 0 for Windows compatibility
    
    def __post_init__(self):
        """Initialize after dataclass creation"""
        # Create directories
        self.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.VIS_DIR.mkdir(parents=True, exist_ok=True)
        
        # Set default centers
        if self.CENTERS is None:
            self.CENTERS = [
                'CVC-300',
                'CVC-ClinicDB',
                'CVC-ColonDB',
                'ETIS-LaribPolypDB',
                'Kvasir',
                'TrainDataset'
            ]
        
        if self.META_TRAIN_CENTERS is None:
            self.META_TRAIN_CENTERS = ['CVC-ClinicDB', 'CVC-ColonDB', 'Kvasir']
        
        if self.META_VAL_CENTERS is None:
            self.META_VAL_CENTERS = ['CVC-300']
        
        if self.META_TEST_CENTERS is None:
            self.META_TEST_CENTERS = ['ETIS-LaribPolypDB']


# Create global config instance
config = Config()