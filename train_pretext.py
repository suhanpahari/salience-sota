# saliency_model/train_pretext.py

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from model_components import VideoSaliencyModel
from config import Config
from utils import get_device, prepare_dummy_data, AverageMeter, save_checkpoint

def train_pretext_stage():
    """
    Main function for training the model in pretext mode (Stage A).
    This stage trains the encoder and decoder on static images.
    """
    print("--- Starting Pretext Training (Stage A) ---")
    cfg = Config.Pretext
    
    # Setup
    device = get_device()
    model = VideoSaliencyModel(mode=cfg.MODE).to(device)
    
    # Loss and Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE)
    
    # Dummy Data
    train_loader = prepare_dummy_data(cfg.NUM_DUMMY_SAMPLES, cfg.IMG_SIZE, cfg.BATCH_SIZE)
    
    # Training Loop
    for epoch in range(cfg.EPOCHS):
        print(f"\nEpoch {epoch + 1}/{cfg.EPOCHS}")
        model.train()
        loss_meter = AverageMeter()
        
        progress_bar = tqdm(train_loader, desc=f"Pretext Epoch {epoch+1}")
        for images, masks in progress_bar:
            images, masks = images.to(device), masks.to(device)
            
            # Forward pass
            outputs = model(images)
            saliency_logits = outputs['saliency_logits']
            
            # Calculate loss
            loss = criterion(saliency_logits, masks)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Update metrics
            loss_meter.update(loss.item(), images.size(0))
            progress_bar.set_postfix(loss=f"{loss_meter.avg:.4f}")
            
    print("\n--- Pretext Training Finished ---")
    
    # Save the model weights
    save_checkpoint(model.state_dict(), Config.CHECKPOINT_PATH, cfg.SAVE_PATH)

if __name__ == "__main__":
    train_pretext_stage()