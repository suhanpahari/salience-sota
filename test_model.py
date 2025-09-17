# saliency_model/test_model.py

import torch
import os
from model_components import VideoSaliencyModel
from config import Config
from utils import get_device, load_checkpoint

def test_final_model():
    """
    Loads the fully trained context model and runs inference on a dummy video clip.
    """
    print("--- Testing Final Model ---")
    cfg = Config.Context
    device = get_device()

    # 1. Build the model
    model = VideoSaliencyModel(mode=cfg.MODE).to(device)

    # 2. Load the trained weights from the context stage
    load_checkpoint(model, Config.CHECKPOINT_PATH, cfg.SAVE_PATH, device)
    model.eval() # Set model to evaluation mode

    # 3. Create a single dummy video clip for inference
    dummy_clip = torch.randn(1, cfg.CLIP_LENGTH, 3, *cfg.IMG_SIZE).to(device)
    print(f"\nInput dummy clip shape: {dummy_clip.shape}")

    # 4. Run inference
    with torch.no_grad():
        outputs = model(dummy_clip)

    # 5. Print and inspect the outputs
    print("\n--- Inference Output ---")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"- Output '{key}':")
            print(f"  - Shape: {value.shape}")
            print(f"  - Device: {value.device}")
            print(f"  - Range: [{value.min():.3f}, {value.max():.3f}]")
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], torch.Tensor):
             print(f"- Output '{key}': List of {len(value)} tensors")
             print(f"  - Shape of first tensor: {value[0].shape}")
        else:
            print(f"- Output '{key}': {type(value)}")

    print("\n--- Test Finished ---")

if __name__ == "__main__":
    test_final_model()