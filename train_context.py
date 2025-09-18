# saliency_model/train_context.py

import torch
import torch.nn as nn
from tqdm import tqdm
import os
from datetime import datetime

from model_components import VideoSaliencyModel
from config import Config
from utils import (
    get_device, get_optimizer, get_scheduler, setup_logger, 
    AverageMeter, EarlyStopping, save_checkpoint, load_checkpoint,
    evaluate_batch, log_metrics
)
# Assuming you have a get_video_loaders function in your dataloader
from dataloader import get_video_loaders 

def validate_model(model, val_loader, criterion, device, logger):
    """Validate the context model and return metrics based on the final saliency map."""
    model.eval()
    val_loss = AverageMeter()
    
    # Metric accumulators
    mae_meter = AverageMeter()
    iou_meter = AverageMeter()
    f_meter = AverageMeter()
    e_meter = AverageMeter()
    
    with torch.no_grad():
        for clips, masks in tqdm(val_loader, desc="Validation", leave=False):
            clips, masks = clips.to(device), masks.to(device)
            
            # Forward pass
            outputs = model(clips)
            
            # Use the final refined saliency map for validation
            final_saliency_logits = outputs['saliency']
            
            # Calculate loss on the final output
            loss = criterion(final_saliency_logits, masks)
            val_loss.update(loss.item(), clips.size(0))
            
            # Calculate metrics
            metrics = evaluate_batch(final_saliency_logits, masks)
            mae_meter.update(metrics['mae'], clips.size(0))
            iou_meter.update(metrics['iou'], clips.size(0))
            f_meter.update(metrics['f_measure'], clips.size(0))
            e_meter.update(metrics['e_measure'], clips.size(0))
    
    val_metrics = {
        'loss': val_loss.avg,
        'mae': mae_meter.avg,
        'iou': iou_meter.avg,
        'f_measure': f_meter.avg,
        'e_measure': e_meter.avg
    }
    
    return val_metrics

def train_context_stage():
    """
    Main function for training the model in context mode (Stage B) with real video datasets.
    """
    print("=" * 60)
    print("STARTING CONTEXT TRAINING (STAGE B)")
    print("=" * 60)
    
    cfg = Config.Context
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(Config.LOG_PATH, f"context_training_{timestamp}.log")
    logger = setup_logger('context_training', log_file)
    
    logger.info("Starting context training (Stage B)")
    logger.info(f"Configuration: {vars(cfg)}")
    
    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create model
    model = VideoSaliencyModel(mode=cfg.MODE).to(device)
    
    # Load pretrained encoder weights from pretext stage
    try:
        pretext_ckpt_path = os.path.join(Config.CHECKPOINT_PATH, cfg.LOAD_PRETEXT_PATH)
        model.load_pretrained_encoder(pretext_ckpt_path, strict=False)
        logger.info(f"Loaded pretext weights from {pretext_ckpt_path}")
    except FileNotFoundError:
        logger.warning(f"Pretext checkpoint not found at {pretext_ckpt_path}. Training encoder from scratch.")
    except Exception as e:
        logger.error(f"An error occurred while loading pretext weights: {e}")

    # Setup loss, optimizer, and scheduler
    saliency_criterion = nn.BCEWithLogitsLoss()
    optimizer = get_optimizer(model, cfg)
    scheduler = get_scheduler(optimizer, cfg)
    
    logger.info(f"Optimizer: {type(optimizer).__name__}")
    if scheduler:
        logger.info(f"Scheduler: {type(scheduler).__name__}")
        
    # Setup data loaders
    try:
        # This function needs to be implemented in your dataloader.py
        train_loader, val_loader = get_video_loaders(Config)
        logger.info(f"Train video clips: {len(train_loader.dataset)}")
        if val_loader:
            logger.info(f"Validation video clips: {len(val_loader.dataset)}")
    except Exception as e:
        logger.error(f"Error loading video datasets: {e}")
        print(f"Error loading video datasets: {e}")
        return

    # Setup early stopping
    early_stopping = EarlyStopping(patience=cfg.EARLY_STOPPING_PATIENCE)
    
    # Resume from checkpoint if available
    if os.path.exists(os.path.join(Config.CHECKPOINT_PATH, cfg.BEST_MODEL_PATH)):
        start_epoch, best_loss = load_checkpoint(
            model, optimizer, Config.CHECKPOINT_PATH, cfg.BEST_MODEL_PATH, device
        )
    else:
        start_epoch, best_loss = 0, float('inf')

    # Training loop
    logger.info("Starting training loop...")
    print(f"\nStarting training for {cfg.EPOCHS} epochs...")
    
    for epoch in range(start_epoch, cfg.EPOCHS):
        print(f"\n{'='*20} Epoch {epoch + 1}/{cfg.EPOCHS} {'='*20}")
        logger.info(f"Epoch {epoch + 1}/{cfg.EPOCHS}")
        
        # Training phase
        model.train()
        train_loss = AverageMeter()
        
        progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")
        for clips, masks in progress_bar:
            clips, masks = clips.to(device), masks.to(device)
            
            # Forward pass
            outputs = model(clips)
            
            # Calculate Combined Loss
            loss_saliency = saliency_criterion(outputs['saliency_logits'], masks)
            actual_error = torch.abs(outputs['saliency_initial'].detach() - masks)
            loss_unc = model.uncertainty_head.compute_uncertainty_loss(
                outputs['uncertainty'], actual_error=actual_error
            ) if 'uncertainty' in outputs else 0.0
            loss_refine = saliency_criterion(outputs['saliency'], masks)
            
            total_loss = (cfg.LOSS_WEIGHTS['saliency'] * loss_saliency +
                          cfg.LOSS_WEIGHTS['uncertainty'] * loss_unc +
                          cfg.LOSS_WEIGHTS['refinement'] * loss_refine)
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            
            if hasattr(cfg, 'GRAD_CLIP_NORM'):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
            
            optimizer.step()
            
            train_loss.update(total_loss.item(), clips.size(0))
            progress_bar.set_postfix({
                'loss': f"{train_loss.avg:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
            })
            
        log_metrics(logger, {'loss': train_loss.avg, 'lr': optimizer.param_groups[0]['lr']}, "Train", epoch + 1)

        # Validation phase
        val_metrics = None
        if val_loader and (epoch + 1) % cfg.VALIDATION_INTERVAL == 0:
            print("Running validation...")
            val_metrics = validate_model(model, val_loader, saliency_criterion, device, logger)
            log_metrics(logger, val_metrics, "Validation", epoch + 1)
            
            print(f"Validation - Loss: {val_metrics['loss']:.4f}, "
                  f"MAE: {val_metrics['mae']:.4f}, "
                  f"IoU: {val_metrics['iou']:.4f}")
            
            is_best = val_metrics['loss'] < best_loss
            if is_best:
                best_loss = val_metrics['loss']
                print(f"New best validation loss: {best_loss:.4f}")
            
            if early_stopping(val_metrics['loss'], model):
                logger.info(f"Early stopping at epoch {epoch + 1}")
                print(f"Early stopping at epoch {epoch + 1}")
                break
        else:
            is_best = train_loss.avg < best_loss
            if is_best:
                best_loss = train_loss.avg

        # Update learning rate
        if scheduler:
            if cfg.LR_SCHEDULER == 'plateau' and val_metrics:
                scheduler.step(val_metrics['loss'])
            else:
                scheduler.step()

        # Save checkpoint
        if (epoch + 1) % cfg.SAVE_INTERVAL == 0 or is_best:
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
            }
            save_checkpoint(
                checkpoint, 
                Config.CHECKPOINT_PATH, 
                cfg.BEST_MODEL_PATH if is_best else cfg.SAVE_PATH,
                is_best=is_best
            )

    print("\n" + "="*60)
    print("CONTEXT TRAINING COMPLETED")
    print("="*60)
    logger.info(f"Context training completed. Best validation loss: {best_loss:.4f}")

if __name__ == "__main__":
    train_context_stage()
