# saliency_model/config.py

import torch
import os

class Config:
    """
    Production configuration for real dataset training.
    Modify these settings based on your hardware and dataset paths.
    """
    # --- General settings ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_PATH = "./checkpoints/"
    LOG_PATH = "./logs/"
    DATA_ROOT = "./dataset/"  # Update this to your actual dataset root
    
    # Create directories if they don't exist
    os.makedirs(CHECKPOINT_PATH, exist_ok=True)
    os.makedirs(LOG_PATH, exist_ok=True)

    # --- Pretext (Stage A) settings ---
    class Pretext:
        MODE = 'pretext'
        EPOCHS = 2000
        BATCH_SIZE = 16  # Adjust based on GPU memory
        IMG_SIZE = (224, 224)
        LEARNING_RATE = 1e-4
        WEIGHT_DECAY = 1e-5
        SAVE_PATH = "pretext_model.pth"
        BEST_MODEL_PATH = "pretext_best.pth"
        
        # Datasets to use for training
        TRAIN_DATASETS = ['DUTS-TR', 'DUT-OMRON', 'ECSSD'] #['DUTS-TR', 'MSRA10K']
        VAL_DATASETS = ['DUTS-TE']  # Add validation datasets
        
        # Training parameters
        SAVE_INTERVAL = 5  # Save checkpoint every N epochs
        VALIDATION_INTERVAL = 1  # Validate every N epochs
        EARLY_STOPPING_PATIENCE = 50  # Stop if no improvement for N epochs
        
        # Learning rate scheduler
        LR_SCHEDULER = 'cosine'  # 'cosine', 'step', or 'plateau'
        LR_STEP_SIZE = 20
        LR_GAMMA = 0.1
        
        # Data augmentation
        USE_AUGMENTATION = True

    # --- Context (Stage B) settings ---
    class Context:
        MODE = 'context'
        EPOCHS = 30
        BATCH_SIZE = 8  # Video clips are memory-intensive
        IMG_SIZE = (224, 224)
        CLIP_LENGTH = 5
        LEARNING_RATE = 5e-5
        WEIGHT_DECAY = 1e-5
        SAVE_PATH = "context_model.pth"
        BEST_MODEL_PATH = "context_best.pth"
        LOAD_PRETEXT_PATH = "pretext_best.pth"  # Load best pretext weights
        
        # Datasets to use for training
        TRAIN_DATASETS = ['DAVIS', 'DAVSOD']
        VAL_DATASETS = ['DAVIS']  # Add validation datasets
        
        # Training parameters
        SAVE_INTERVAL = 5
        VALIDATION_INTERVAL = 1
        EARLY_STOPPING_PATIENCE = 8
        
        # Learning rate scheduler
        LR_SCHEDULER = 'cosine'
        LR_STEP_SIZE = 15
        LR_GAMMA = 0.1
        
        # Loss weights for combining different loss components
        LOSS_WEIGHTS = {
            'saliency': 1.0,
            'uncertainty': 0.2,
            'temporal': 0.5,
            'refinement': 0.1
        }
        
        # Gradient clipping
        GRAD_CLIP_NORM = 1.0
        
        # Data augmentation
        USE_AUGMENTATION = True

    # --- Validation settings ---
    class Validation:
        METRICS = ['mae', 'f_measure', 'e_measure', 'iou']
        SAVE_PREDICTIONS = False  # Save validation predictions
        PRED_SAVE_PATH = "./predictions/"