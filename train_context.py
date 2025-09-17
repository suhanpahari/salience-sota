# saliency_model/train_context.py

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

from model_components import VideoSaliencyModel
from config import Config
from utils import get_device, prepare_dummy_video_data, AverageMeter, save_checkpoint

def train_context_stage():
    """
    Main function for training the model in context mode (Stage B).
    This stage trains the full video model, including temporal components.
    """
    print("--- Starting Context Training (Stage B) ---")
    cfg = Config.Context
    
    # Setup
    device = get_device()
    model = VideoSaliencyModel(mode=cfg.MODE).to(device)
    
    # Load pretrained encoder weights from pretext stage
    try:
        pretext_ckpt_path = os.path.join(Config.CHECKPOINT_PATH, cfg.LOAD_PRETEXT_PATH)
        model.load_pretrained_encoder(pretext_ckpt_path, strict=False)
    except FileNotFoundError:
        print(f"Warning: Pretext checkpoint not found at {pretext_ckpt_path}. Training encoder from scratch.")
    except Exception as e:
        print(f"An error occurred while loading pretext weights: {e}")

    # Loss and Optimizer
    saliency_criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE)
    
    # Dummy Data
    train_loader = prepare_dummy_video_data(
        cfg.NUM_DUMMY_SAMPLES, cfg.CLIP_LENGTH, cfg.IMG_SIZE, cfg.BATCH_SIZE
    )
    
    # Training Loop
    for epoch in range(cfg.EPOCHS):
        print(f"\nEpoch {epoch + 1}/{cfg.EPOCHS}")
        model.train()
        loss_meter = AverageMeter()
        
        progress_bar = tqdm(train_loader, desc=f"Context Epoch {epoch+1}")
        for clips, masks in progress_bar:
            clips, masks = clips.to(device), masks.to(device)
            
            # Forward pass
            outputs = model(clips)
            
            # --- Calculate Combined Loss ---
            # 1. Main Saliency Loss (on initial prediction)
            loss_saliency = saliency_criterion(outputs['saliency_logits'], masks)
            
            # 2. Uncertainty Loss (guides uncertainty to match error)
            # For this dummy run, we create a dummy error map
            actual_error = torch.abs(outputs['saliency_initial'].detach() - masks)
            loss_unc = model.uncertainty_head.compute_uncertainty_loss(
                outputs['uncertainty'], actual_error=actual_error
            ) if 'uncertainty' in outputs else 0.0

            # 3. Refinement Loss (on final refined map)
            loss_refine = saliency_criterion(outputs['saliency'], masks)
            
            # 4. Temporal Loss (consistency between frames - needs previous frame's GT, simplified here)
            # The model's forward pass does not compute temporal loss by default.
            # For a real implementation, you'd calculate flow and warped loss here.
            # We will skip it for this dummy training to keep it simple.
            loss_temporal = 0.0
            
            # Combine losses with weights from config
            total_loss = (cfg.LOSS_WEIGHTS['saliency'] * loss_saliency +
                          cfg.LOSS_WEIGHTS['uncertainty'] * loss_unc +
                          cfg.LOSS_WEIGHTS['refinement'] * loss_refine)

            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            loss_meter.update(total_loss.item(), clips.size(0))
            progress_bar.set_postfix(loss=f"{loss_meter.avg:.4f}")
            
    print("\n--- Context Training Finished ---")
    
    save_checkpoint(model.state_dict(), Config.CHECKPOINT_PATH, cfg.SAVE_PATH)

if __name__ == "__main__":
    train_context_stage()