# # saliency_project/config.py

# import torch
# import os

# DATA_PATH = os.path.join(os.getcwd(), 'dataset', 'ECSSD')  # Absolute path based on current working directory
# IMAGE_DIR = 'images'
# MASK_DIR = 'ground_truth_mask'
# IMAGE_SIZE = (224, 224) # Input image size



# # --- Data Splitting ---
# SPLIT_RATIOS = {'train': 0.7, 'val': 0.15, 'test': 0.15}
# RANDOM_SEED = 42 # For reproducible splits

# # --- Training Configuration ---
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# BACKBONE = 'vit' # Choose from 'vit', 'mamba', 'hybrid'
# BATCH_SIZE = 8 # Set to 1 for initial CPU testing, increase for GPU training
# NUM_EPOCHS = 2 # Set to 1 for initial CPU testing, increase for GPU training
# LEARNING_RATE = 1e-4
# WEIGHT_DECAY = 1e-5# For F-measure calculation
# BETA_SQUARED = 0.3 # For F-measure calculation
# # --- Model Saving ---
# CHECKPOINT_DIR = 'checkpoints'
# BEST_MODEL_NAME = f'best_saliency_model_{BACKBONE}.pth'

# saliency_model/config.py

import torch

class Config:
    """
    Holds all configurations for the project in one place.
    Modify these settings to scale up for real training on a GPU.
    """
    # --- General settings ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_PATH = "./checkpoints/" # Folder to save model weights

    # --- Pretext (Stage A) settings ---
    class Pretext:
        MODE = 'pretext'
        EPOCHS = 1  # For dummy CPU training
        BATCH_SIZE = 2 # Small batch size for CPU
        IMG_SIZE = (224, 224)
        LEARNING_RATE = 1e-4
        SAVE_PATH = "pretext_model.pth"
        NUM_DUMMY_SAMPLES = 16 # Number of dummy images to generate

    # --- Context (Stage B) settings ---
    class Context:
        MODE = 'context'
        EPOCHS = 1 # For dummy CPU training
        BATCH_SIZE = 1 # Video clips are memory-intensive
        IMG_SIZE = (224, 224)
        CLIP_LENGTH = 5 # Number of frames per clip
        LEARNING_RATE = 5e-5
        SAVE_PATH = "context_model.pth"
        LOAD_PRETEXT_PATH = "pretext_model.pth" # Load weights from Stage A
        NUM_DUMMY_SAMPLES = 8 # Number of dummy video clips to generate
        
        # Loss weights for combining different loss components
        LOSS_WEIGHTS = {
            'saliency': 1.0,
            'uncertainty': 0.2,
            'temporal': 0.5,
            'refinement': 0.1
        }