# saliency_project/utils.py

import numpy as np
import torch
import config

def calculate_mae(pred, gt):
    """Calculate Mean Absolute Error."""
    mae = np.mean(np.abs(pred - gt))
    return mae

def calculate_f_measure(pred, gt, beta_squared=config.BETA_SQUARED):
    """Calculate F-measure score."""
    # Binarize the prediction at 255 thresholds
    thresholds = np.linspace(0, 1, 256)
    
    # Ensure gt is binary
    gt_binary = (gt > 0.5).astype(np.float32)
    
    f_scores = []
    for thresh in thresholds:
        pred_binary = (pred >= thresh).astype(np.float32)
        
        tp = np.sum((pred_binary == 1) & (gt_binary == 1))
        fp = np.sum((pred_binary == 1) & (gt_binary == 0))
        fn = np.sum((pred_binary == 0) & (gt_binary == 1))
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        
        f_score = (1 + beta_squared) * (precision * recall) / (beta_squared * precision + recall + 1e-8)
        f_scores.append(f_score)
        
    return np.max(f_scores)

def _object(pred, gt):
    """Object-based similarity metric."""
    fg = pred * gt
    bg = (1 - pred) * (1 - gt)
    
    u = np.mean(gt)
    if u == 0:
        return np.mean(bg)
    elif u == 1:
        return np.mean(fg)
    else:
        return u * np.sum(fg) / np.sum(gt) + (1-u) * np.sum(bg) / np.sum(1-gt)

def _S_region(pred, gt):
    """Region-based similarity metric."""
    X, Y = np.mean(pred), np.mean(gt)
    sigma_x = np.std(pred)
    sigma_y = np.std(gt)
    
    # Covariance using the formula cov(X,Y) = E[XY] - E[X]E[Y]
    sigma_xy = np.mean(pred * gt) - X * Y
    
    alpha = 2 * X * Y / (X**2 + Y**2 + 1e-8)
    beta = 2 * sigma_x * sigma_y / (sigma_x**2 + sigma_y**2 + 1e-8)
    gamma = 2 * sigma_xy / (sigma_x**2 + sigma_y**2 + 1e-8)
    
    return alpha * 0.5 + beta * 0.3 + gamma * 0.2

def calculate_s_measure(pred, gt):
    """
    Calculate S-measure. A simplified numpy implementation.
    For official results, use a standard library like pysodmetrics.
    """
    alpha = 0.5
    y = np.mean(gt)
    if y == 0:
        x = np.mean(pred)
        s_region = 1.0 - x
        s_object = 1.0 - x
    elif y == 1:
        x = np.mean(pred)
        s_region = x
        s_object = x
    else:
        s_object = _object(pred, gt)
        s_region = _S_region(pred, gt)

    return alpha * s_object + (1 - alpha) * s_region

def save_checkpoint(state, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)

def load_checkpoint(checkpoint, model):
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])