# saliency_model/datasets/video_loader.py

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random

# --- Define dataset-specific paths ---
VIDEO_DATASET_PATHS = {
    'DAVIS': {
        'frames': 'JPEGImages/480p',
        'masks': 'Annotations/480p'
    },
    'DAVSOD': {
        'frames': 'train',
        'masks': 'train_masks'
    }
    # Add other video datasets here
}

class VideoDataset(Dataset):
    """
    PyTorch Dataset for loading video saliency clips.
    """
    def __init__(self, dataset_names, root_path, image_size, clip_len, is_train=True):
        self.image_size = image_size
        self.clip_len = clip_len
        self.is_train = is_train
        self.clips = []

        for name in dataset_names:
            if name not in VIDEO_DATASET_PATHS:
                print(f"Warning: Dataset '{name}' path configuration not found. Skipping.")
                continue

            frame_dir = os.path.join(root_path, name, VIDEO_DATASET_PATHS[name]['frames'])
            mask_dir = os.path.join(root_path, name, VIDEO_DATASET_PATHS[name]['masks'])
            
            # Each subfolder is a video sequence
            for seq_name in sorted(os.listdir(frame_dir)):
                seq_frame_dir = os.path.join(frame_dir, seq_name)
                seq_mask_dir = os.path.join(mask_dir, seq_name)
                
                frames = sorted(os.listdir(seq_frame_dir))
                if len(frames) >= clip_len:
                    # Create clips from the sequence
                    for i in range(len(frames) - clip_len + 1):
                        frame_paths = [os.path.join(seq_frame_dir, f) for f in frames[i:i+clip_len]]
                        mask_paths = [os.path.join(seq_mask_dir, f.replace('.jpg', '.png')) for f in frames[i:i+clip_len]]
                        self.clips.append((frame_paths, mask_paths))
        
        # Define transformations
        self.transform_img = self.get_img_transform()
        self.transform_mask = self.get_mask_transform()

    def get_img_transform(self):
        # Augmentations for video should be consistent across a clip
        # For simplicity, we apply basic transformations here
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def get_mask_transform(self):
        return transforms.Compose([
            transforms.Resize(self.image_size, interpolation=Image.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        frame_paths, mask_paths = self.clips[idx]
        
        clip_frames = []
        clip_masks = []

        for frame_path, mask_path in zip(frame_paths, mask_paths):
            frame = Image.open(frame_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')

            clip_frames.append(self.transform_img(frame))
            clip_masks.append(self.transform_mask(mask))

        # Stack frames to form a clip tensor: [T, C, H, W]
        clip_frames = torch.stack(clip_frames, 0)
        clip_masks = torch.stack(clip_masks, 0)

        # Permute to [C, T, H, W] for models that expect this format
        # Or keep as [T, C, H, W] - let's match the model's expectation.
        # The model's forward pass converts [B, T, C, H, W] to a list of frames.
        # So loader should output [T, C, H, W] which DataLoader batches to [B, T, C, H, W].
        
        # Return the clip and the mask for the middle frame as the target
        middle_frame_idx = self.clip_len // 2
        target_mask = clip_masks[middle_frame_idx]

        return clip_frames, target_mask

def get_video_loaders(cfg):
    """
    Creates and returns the data loaders for context (Stage B) training.
    """
    train_dataset = VideoDataset(
        dataset_names=cfg.Context.TRAIN_DATASETS,
        root_path=cfg.DATA_ROOT,
        image_size=cfg.Context.IMG_SIZE,
        clip_len=cfg.Context.CLIP_LENGTH,
        is_train=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.Context.BATCH_SIZE,
        shuffle=True,
        num_workers=4, # Adjust based on your system
        pin_memory=True
    )

    print(f"Created video train loader with {len(train_dataset)} clips.")
    return train_loader, None # Returning None for val_loader