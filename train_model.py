# saliency_project/train_model.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import config
from model import SaliencyModel
from load_dataset import get_loaders
from utils import save_checkpoint

def train_one_epoch(loader, model, optimizer, loss_fn, scaler, device):
    """Runs one training epoch."""
    loop = tqdm(loader, leave=True)
    running_loss = 0.0

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=device)
        targets = targets.to(device=device)

        # forward
        with torch.cuda.amp.autocast() if device == "cuda" else torch.autocast(device_type=device):
            predictions = model(data)
            loss = loss_fn(predictions, targets)
        
        # backward
        optimizer.zero_grad()
        if device == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        loop.set_postfix(loss=loss.item())
        
    return running_loss / len(loader)


def validate(loader, model, loss_fn, device):
    """Runs validation."""
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            loss = loss_fn(preds, y)
            val_loss += loss.item()

    model.train()
    return val_loss / len(loader)


def main():
    print(f"--- Starting Training ---")
    print(f"Device: {config.DEVICE}, Backbone: {config.BACKBONE}, Epochs: {config.NUM_EPOCHS}")

    # Create checkpoint directory
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    model = SaliencyModel(backbone_name=config.BACKBONE).to(config.DEVICE)
    
    # Loss: BCE is standard. BCE + IoU can improve boundary sharpness.
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    
    train_loader, val_loader, _ = get_loaders()
    
    # For mixed precision training on GPU
    scaler = torch.cuda.amp.GradScaler() if config.DEVICE == "cuda" else None

    best_val_loss = float('inf')

    for epoch in range(config.NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{config.NUM_EPOCHS} ---")
        
        train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, scaler, config.DEVICE)
        print(f"Average Training Loss: {train_loss:.4f}")
        
        val_loss = validate(val_loader, model, loss_fn, config.DEVICE)
        print(f"Average Validation Loss: {val_loss:.4f}")

        # Save checkpoint if it's the best one
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }
            save_path = os.path.join(config.CHECKPOINT_DIR, config.BEST_MODEL_NAME)
            save_checkpoint(checkpoint, filename=save_path)
            
    print("--- Training Finished ---")

if __name__ == "__main__":
    main()