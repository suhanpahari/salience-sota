import torch
import torch.nn as nn
import torch.optim as optim
import os
import logging
import numpy as np
from typing import Tuple, Dict, Any
from datetime import datetime

class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    def __init__(self, patience=10, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif self.best_loss - val_loss > self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1

        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False

    def save_checkpoint(self, model):
        """Saves model when validation loss decreases."""
        self.best_weights = model.state_dict().copy()

def setup_logger(name: str, log_file: str, level=logging.INFO):
    """Setup logger with file and console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear any existing handlers
    logger.handlers = []
    
    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger

def get_device():
    """Gets the device with detailed information."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name()}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return device
    print("Using CPU device.")
    return torch.device("cpu")

def get_optimizer(model, cfg):
    """Create optimizer based on configuration."""
    if hasattr(cfg, 'OPTIMIZER') and cfg.OPTIMIZER.lower() == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg.LEARNING_RATE,
            weight_decay=cfg.WEIGHT_DECAY,
            momentum=0.9
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.LEARNING_RATE,
            weight_decay=cfg.WEIGHT_DECAY
        )
    return optimizer

def get_scheduler(optimizer, cfg):
    """Create learning rate scheduler based on configuration."""
    if cfg.LR_SCHEDULER == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=cfg.LR_STEP_SIZE, 
            gamma=cfg.LR_GAMMA
        )
    elif cfg.LR_SCHEDULER == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=cfg.EPOCHS
        )
    elif cfg.LR_SCHEDULER == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            factor=cfg.LR_GAMMA, 
            patience=5
        )
    else:
        scheduler = None
    
    return scheduler

def save_checkpoint(state: Dict[str, Any], checkpoint_path: str, filename: str, is_best: bool = False):
    """Save model checkpoint."""
    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)
    
    filepath = os.path.join(checkpoint_path, filename)
    torch.save(state, filepath)
    
    if is_best:
        best_filepath = os.path.join(checkpoint_path, 'best_' + filename)
        torch.save(state, best_filepath)

def load_checkpoint(model, optimizer, checkpoint_path: str, filename: str, device):
    """Load model checkpoint."""
    filepath = os.path.join(checkpoint_path, filename)
    try:
        checkpoint = torch.load(filepath, map_location=device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        best_loss = checkpoint.get('best_loss', float('inf'))
        
        print(f"Checkpoint loaded from {filepath}")
        print(f"Resuming from epoch {epoch}, best loss: {best_loss:.4f}")
        
        return epoch, best_loss
    except FileNotFoundError:
        print(f"Checkpoint not found at {filepath}")
        return 0, float('inf')

# --- Evaluation Metrics ---

def calculate_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Calculate Mean Absolute Error."""
    return torch.mean(torch.abs(pred - target)).item()

def calculate_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Calculate Intersection over Union."""
    pred_binary = (pred > threshold).float()
    target_binary = (target > threshold).float()
    
    intersection = torch.sum(pred_binary * target_binary).item()
    union = torch.sum(torch.clamp(pred_binary + target_binary, 0, 1)).item()
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union

def calculate_f_measure(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """Calculate F-measure, precision, and recall."""
    pred_binary = (pred > threshold).float()
    target_binary = (target > threshold).float()
    
    tp = torch.sum(pred_binary * target_binary).item()
    fp = torch.sum(pred_binary * (1 - target_binary)).item()
    fn = torch.sum((1 - pred_binary) * target_binary).item()
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f_measure = 2 * precision * recall / (precision + recall + 1e-8)
    
    return {
        'f_measure': f_measure,
        'precision': precision,
        'recall': recall
    }

def calculate_e_measure(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Calculate Enhanced-alignment measure (E-measure)."""
    # Simplified E-measure calculation
    pred_mean = torch.mean(pred)
    target_mean = torch.mean(target)
    
    if target_mean == 0:  # All background
        return 1.0 - pred_mean
    elif target_mean == 1:  # All foreground
        return pred_mean
    else:
        # Enhanced alignment measure
        align_matrix = 1.0 - torch.abs(pred - target)
        return torch.mean(align_matrix).item()

def evaluate_batch(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """Evaluate a batch of predictions."""
    # Apply sigmoid if predictions are logits
    if pred.min() < 0 or pred.max() > 1:
        pred = torch.sigmoid(pred)
    
    # Ensure same shape
    if pred.shape != target.shape:
        pred = torch.nn.functional.interpolate(
            pred, size=target.shape[-2:], mode='bilinear', align_corners=False
        )
    
    # Calculate metrics
    mae = calculate_mae(pred, target)
    iou = calculate_iou(pred, target)
    f_metrics = calculate_f_measure(pred, target)
    e_measure = calculate_e_measure(pred, target)
    
    return {
        'mae': mae,
        'iou': iou,
        'f_measure': f_metrics['f_measure'],
        'precision': f_metrics['precision'],
        'recall': f_metrics['recall'],
        'e_measure': e_measure
    }

def log_metrics(logger, metrics: Dict[str, float], phase: str, epoch: int):
    """Log metrics to logger."""
    log_str = f"{phase} - Epoch {epoch}: "
    log_str += ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
    logger.info(log_str)

def print_model_summary(model, input_shape):
    """Print model summary."""
    def get_model_params(model):
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total_params, trainable_params
    
    total, trainable = get_model_params(model)
    print(f"Model Summary:")
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Input shape: {input_shape}")
    print("-" * 50)