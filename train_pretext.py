# saliency_model/train_pretext.py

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
    evaluate_batch, log_metrics, print_model_summary
)
from dataloader import get_image_loaders

def validate_model(model, val_loader, criterion, device, logger):
    """Validate the model and return metrics."""
    model.eval()
    val_loss = AverageMeter()
    
    # Metric accumulators
    mae_meter = AverageMeter()
    iou_meter = AverageMeter()
    f_meter = AverageMeter()
    e_meter = AverageMeter()
    
    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Validation", leave=False):
            images, masks = images.to(device), masks.to(device)
            
            # Forward pass
            outputs = model(images)
            saliency_logits = outputs['saliency_logits']
            
            # Calculate loss
            loss = criterion(saliency_logits, masks)
            val_loss.update(loss.item(), images.size(0))
            
            # Calculate metrics
            metrics = evaluate_batch(saliency_logits, masks)
            mae_meter.update(metrics['mae'], images.size(0))
            iou_meter.update(metrics['iou'], images.size(0))
            f_meter.update(metrics['f_measure'], images.size(0))
            e_meter.update(metrics['e_measure'], images.size(0))
    
    val_metrics = {
        'loss': val_loss.avg,
        'mae': mae_meter.avg,
        'iou': iou_meter.avg,
        'f_measure': f_meter.avg,
        'e_measure': e_meter.avg
    }
    
    return val_metrics

def train_pretext_stage():
    """
    Main function for training the model in pretext mode (Stage A) with real datasets.
    """
    print("=" * 60)
    print("STARTING PRETEXT TRAINING (STAGE A)")
    print("=" * 60)
    
    cfg = Config.Pretext
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(Config.LOG_PATH, f"pretext_training_{timestamp}.log")
    logger = setup_logger('pretext_training', log_file)
    
    logger.info("Starting pretext training (Stage A)")
    logger.info(f"Configuration: {vars(cfg)}")
    
    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create model
    model = VideoSaliencyModel(mode=cfg.MODE).to(device)
    print_model_summary(model, (cfg.BATCH_SIZE, 3, *cfg.IMG_SIZE))
    
    # Setup loss, optimizer, and scheduler
    criterion = nn.BCEWithLogitsLoss()
    optimizer = get_optimizer(model, cfg)
    scheduler = get_scheduler(optimizer, cfg)
    
    logger.info(f"Optimizer: {type(optimizer).__name__}")
    if scheduler:
        logger.info(f"Scheduler: {type(scheduler).__name__}")
    
    # Setup data loaders
    try:
        train_loader, val_loader = get_image_loaders(Config)
        logger.info(f"Train samples: {len(train_loader.dataset)}")
        if val_loader:
            logger.info(f"Validation samples: {len(val_loader.dataset)}")
    except Exception as e:
        logger.error(f"Error loading datasets: {e}")
        print(f"Error loading datasets: {e}")
        return
    
    # Setup early stopping
    early_stopping = EarlyStopping(patience=cfg.EARLY_STOPPING_PATIENCE)
    
    # # Resume from checkpoint if available
    # start_epoch, best_loss = load_checkpoint(
    #     model, optimizer, Config.CHECKPOINT_PATH, cfg.SAVE_PATH, device
    # )

    start_epoch, best_loss = 0, float('inf')

    # if os.path.exists(os.path.join(Config.CHECKPOINT_PATH, cfg.BEST_MODEL_PATH)):
    #     start_epoch, best_loss = load_checkpoint(
    #         model, optimizer, Config.CHECKPOINT_PATH, cfg.BEST_MODEL_PATH, device
    #     )
    # else:
    #     start_epoch, best_loss = 0, float('inf')
    
    # Training loop
    logger.info("Starting training loop...")
    print(f"\nStarting training for {cfg.EPOCHS} epochs...")
    print(f"Batch size: {cfg.BATCH_SIZE}, Learning rate: {cfg.LEARNING_RATE}")
    
    for epoch in range(start_epoch, cfg.EPOCHS):
        print(f"\n{'='*20} Epoch {epoch + 1}/{cfg.EPOCHS} {'='*20}")
        logger.info(f"Epoch {epoch + 1}/{cfg.EPOCHS}")
        
        # Training phase
        model.train()
        train_loss = AverageMeter()
        
        # Training metrics
        mae_meter = AverageMeter()
        iou_meter = AverageMeter()
        
        progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")
        for batch_idx, (images, masks) in enumerate(progress_bar):
            images, masks = images.to(device), masks.to(device)
            
            # Forward pass
            outputs = model(images)
            saliency_logits = outputs['saliency_logits']
            
            # Calculate loss
            loss = criterion(saliency_logits, masks)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (optional)
            if hasattr(cfg, 'GRAD_CLIP_NORM'):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
            
            optimizer.step()
            
            # Update metrics
            train_loss.update(loss.item(), images.size(0))
            
            # Calculate training metrics every 100 batches
            if batch_idx % 100 == 0:
                with torch.no_grad():
                    metrics = evaluate_batch(saliency_logits, masks)
                    mae_meter.update(metrics['mae'], images.size(0))
                    iou_meter.update(metrics['iou'], images.size(0))
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{train_loss.avg:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
            })
        
        # Log training metrics
        train_metrics = {
            'loss': train_loss.avg,
            'mae': mae_meter.avg,
            'iou': iou_meter.avg,
            'lr': optimizer.param_groups[0]['lr']
        }
        log_metrics(logger, train_metrics, "Train", epoch + 1)
        
        # Validation phase
        val_metrics = None
        if val_loader and (epoch + 1) % cfg.VALIDATION_INTERVAL == 0:
            print("Running validation...")
            val_metrics = validate_model(model, val_loader, criterion, device, logger)
            log_metrics(logger, val_metrics, "Validation", epoch + 1)
            
            print(f"Validation - Loss: {val_metrics['loss']:.4f}, "
                  f"MAE: {val_metrics['mae']:.4f}, "
                  f"IoU: {val_metrics['iou']:.4f}")
            
            # Check for best model
            if val_metrics['loss'] < best_loss:
                best_loss = val_metrics['loss']
                is_best = True
                print(f"New best validation loss: {best_loss:.4f}")
            else:
                is_best = False
            
            # Early stopping check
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
            # Convert config to a regular dict, excluding any non-picklable objects
            config_dict = {}
            for key, value in vars(cfg).items():
                if isinstance(value, (int, float, str, bool, list, dict, tuple)):
                    config_dict[key] = value

            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
                'config': config_dict
            }
            
            save_checkpoint(
                checkpoint, 
                Config.CHECKPOINT_PATH, 
                cfg.BEST_MODEL_PATH if is_best else cfg.SAVE_PATH,
                is_best=is_best
            )
            
            if is_best:
                print(f"Best model saved with loss: {best_loss:.4f}")
                logger.info(f"Best model saved with loss: {best_loss:.4f}")
    
    print("\n" + "="*60)
    print("PRETEXT TRAINING COMPLETED")
    print("="*60)
    logger.info("Pretext training completed")
    logger.info(f"Best validation loss: {best_loss:.4f}")
    
    print(f"Best model saved to: {os.path.join(Config.CHECKPOINT_PATH, cfg.BEST_MODEL_PATH)}")
    print(f"Training log saved to: {log_file}")

if __name__ == "__main__":
    train_pretext_stage()