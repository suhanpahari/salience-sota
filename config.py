# saliency_project/config.py

import torch

# --- Dataset Configuration ---
DATA_PATH = '../dataset/ECSSD/' # Path to the ECSSD dataset root
IMAGE_DIR = 'images'
MASK_DIR = 'ground_truth_mask'
IMAGE_SIZE = (224, 224) # Input image size

# --- Data Splitting ---
SPLIT_RATIOS = {'train': 0.7, 'val': 0.15, 'test': 0.15}
RANDOM_SEED = 42 # For reproducible splits

# --- Training Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONE = 'vit' # Choose from 'vit', 'mamba', 'hybrid'
BATCH_SIZE = 8
NUM_EPOCHS = 1 # Set to 1 for initial CPU testing, increase for GPU training
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
BETA_SQUARED = 0.3 # For F-measure calculation

# --- Model Saving ---
CHECKPOINT_DIR = 'checkpoints'
BEST_MODEL_NAME = f'best_saliency_model_{BACKBONE}.pth'