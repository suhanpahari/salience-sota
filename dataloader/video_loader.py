import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# --- Define dataset-specific paths ---
VIDEO_DATASET_PATHS = {
    'DAVIS': {
        'frames': 'JPEGImages/480p',
        'masks': 'Annotations/480p'
    },
    'DAVSOD': {
        'custom_structure': True  # Handle separately
    }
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

            if VIDEO_DATASET_PATHS[name].get('custom_structure', False):
                # Custom structure for DAVSOD
                split_folder = 'TrainingSet' if is_train else 'ValidationSet'
                inner_folder = 'Training Set' if is_train else 'Validation Set'

                davsod_path = os.path.join(root_path, name, split_folder, inner_folder)
                if not os.path.exists(davsod_path):
                    print(f"[ERROR] DAVSOD path not found: {davsod_path}")
                    continue

                for seq_name in sorted(os.listdir(davsod_path)):
                    seq_path = os.path.join(davsod_path, seq_name)
                    img_dir = os.path.join(seq_path, 'Imgs')
                    mask_dir = os.path.join(seq_path, 'GT_object_level')

                    if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
                        print(f"[WARN] Skipping {seq_name}: missing 'Imgs' or 'GT_object_level'")
                        continue

                    frames = sorted(os.listdir(img_dir))
                    if len(frames) < clip_len:
                        continue

                    for i in range(len(frames) - clip_len + 1):
                        frame_paths = [os.path.join(img_dir, f) for f in frames[i:i+clip_len]]
                        mask_paths = [os.path.join(mask_dir, f.replace('.jpg', '.png')) for f in frames[i:i+clip_len]]
                        self.clips.append((frame_paths, mask_paths))

            else:
                # Standard folder structure (e.g. DAVIS)
                frame_dir = os.path.join(root_path, name, VIDEO_DATASET_PATHS[name]['frames'])
                mask_dir = os.path.join(root_path, name, VIDEO_DATASET_PATHS[name]['masks'])

                for seq_name in sorted(os.listdir(frame_dir)):
                    seq_frame_dir = os.path.join(frame_dir, seq_name)
                    seq_mask_dir = os.path.join(mask_dir, seq_name)

                    if not os.path.isdir(seq_frame_dir) or not os.path.isdir(seq_mask_dir):
                        print(f"[WARN] Skipping {seq_name}: missing frames or masks")
                        continue

                    frames = sorted(os.listdir(seq_frame_dir))
                    if len(frames) < clip_len:
                        continue

                    for i in range(len(frames) - clip_len + 1):
                        frame_paths = [os.path.join(seq_frame_dir, f) for f in frames[i:i+clip_len]]
                        mask_paths = [os.path.join(seq_mask_dir, f.replace('.jpg', '.png')) for f in frames[i:i+clip_len]]
                        self.clips.append((frame_paths, mask_paths))

        if not self.clips:
            print("[WARN] No video clips loaded. Check dataset paths and clip length.")

        # Define transformations
        self.transform_img = self.get_img_transform()
        self.transform_mask = self.get_mask_transform()

    def get_img_transform(self):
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

        clip_frames = torch.stack(clip_frames, 0)  # [T, C, H, W]
        clip_masks = torch.stack(clip_masks, 0)

        middle_frame_idx = self.clip_len // 2
        target_mask = clip_masks[middle_frame_idx]

        return clip_frames, target_mask


def get_video_loaders(cfg):
    """
    Creates and returns train and validation loaders for video saliency.
    """
    train_dataset = VideoDataset(
        dataset_names=cfg.Context.TRAIN_DATASETS,
        root_path=cfg.DATA_ROOT,
        image_size=cfg.Context.IMG_SIZE,
        clip_len=cfg.Context.CLIP_LENGTH,
        is_train=True
    )

    val_dataset = VideoDataset(
        dataset_names=cfg.Context.TRAIN_DATASETS,  # Use same dataset name
        root_path=cfg.DATA_ROOT,
        image_size=cfg.Context.IMG_SIZE,
        clip_len=cfg.Context.CLIP_LENGTH,
        is_train=False  # Load from validation split
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.Context.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.Context.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Created video train loader with {len(train_dataset)} clips.")
    print(f"Created video val loader with {len(val_dataset)} clips.")
    return train_loader, val_loader