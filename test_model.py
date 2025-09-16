# # saliency_project/test_model.py

# import os
# import torch
# from tqdm import tqdm
# import numpy as np

# import config
# from model import SaliencyModel
# from load_dataset import get_loaders
# from utils import calculate_mae, calculate_f_measure, calculate_s_measure

# def main():
#     print(f"--- Starting Evaluation on Test Set ---")
    
#     # Load test data
#     _, _, test_loader = get_loaders()
    
#     # Initialize model
#     model = SaliencyModel(backbone_name=config.BACKBONE).to(config.DEVICE)
    
#     # Load checkpoint
#     checkpoint_path = os.path.join(config.CHECKPOINT_DIR, config.BEST_MODEL_NAME)
#     if not os.path.exists(checkpoint_path):
#         raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Please train the model first.")
        
#     checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
#     model.load_state_dict(checkpoint['state_dict'])
#     print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'N/A')}")
    
#     model.eval()
    
#     # Initialize metric lists
#     maes, f_measures, s_measures = [], [], []

#     with torch.no_grad():
#         for image, mask in tqdm(test_loader, desc="Evaluating"):
#             image = image.to(config.DEVICE)
            
#             # Get prediction
#             pred_logits = model(image)
#             pred_prob = torch.sigmoid(pred_logits).squeeze().cpu().numpy()
            
#             # Get ground truth mask
#             gt_mask = mask.squeeze().cpu().numpy()
            
#             # Ensure prediction is resized to mask size if needed (shouldn't be necessary with this model)
#             if pred_prob.shape != gt_mask.shape:
#                 # Basic resize, for more complex models might need interpolation options
#                 from skimage.transform import resize
#                 pred_prob = resize(pred_prob, gt_mask.shape, anti_aliasing=True)

#             # Binarize GT for F-measure and S-measure
#             gt_mask_binary = (gt_mask > 0.5).astype(np.float32)

#             # Calculate metrics
#             maes.append(calculate_mae(pred_prob, gt_mask_binary))
#             f_measures.append(calculate_f_measure(pred_prob, gt_mask_binary))
#             s_measures.append(calculate_s_measure(pred_prob, gt_mask_binary))

#     # Calculate average metrics
#     avg_mae = np.mean(maes)
#     avg_f_measure = np.mean(f_measures)
#     avg_s_measure = np.mean(s_measures)

#     print("\n--- Evaluation Results ---")
#     print(f"Mean Absolute Error (MAE): {avg_mae:.4f}")
#     print(f"Max F-measure (β²=0.3):   {avg_f_measure:.4f}")
#     print(f"S-measure:                 {avg_s_measure:.4f}")
#     print("--------------------------")

# if __name__ == "__main__":
#     main()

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