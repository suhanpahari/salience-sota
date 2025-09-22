# saliency_model/datasets/image_loader.py

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# --- Define dataset-specific paths ---
# This allows the loader to work with different folder structures.
DATASET_PATHS = {
    'DUTS-TR': {
        'images': 'DUTS-TR-Image',
        'masks': 'DUTS-TR-Mask'
    },
    'DUTS-TE': {
        'images': 'DUTS-TE-Image',
        'masks': 'DUTS-TE-Mask'
    },

    'ECSSD': {
        'images': 'images',
        'masks': 'ground_truth_mask'
    },

    'DUT-OMRON': {
        'images': 'DUT-OMRON-image',
        'masks': 'DUT-OMRON-masks'
    }
}

class ImageDataset(Dataset):
    """
    PyTorch Dataset for loading static saliency images.
    """
    def __init__(self, dataset_names, root_path, image_size, is_train=True):
        self.image_size = image_size
        self.is_train = is_train
        self.image_paths = []
        self.mask_paths = []

        for name in dataset_names:
            if name not in DATASET_PATHS:
                print(f"Warning: Dataset '{name}' path configuration not found. Skipping.")
                continue
            
            image_dir = os.path.join(root_path, name, DATASET_PATHS[name]['images'])
            mask_dir = os.path.join(root_path, name, DATASET_PATHS[name]['masks'])

            for img_file in os.listdir(image_dir):
                # Ensure the corresponding mask exists
                mask_file_png = img_file.replace('.jpg', '.png')
                if os.path.exists(os.path.join(mask_dir, mask_file_png)):
                    self.image_paths.append(os.path.join(image_dir, img_file))
                    self.mask_paths.append(os.path.join(mask_dir, mask_file_png))

        # Define transformations
        self.transform_img = self.get_img_transform()
        self.transform_mask = self.get_mask_transform()

    def get_img_transform(self):
        if self.is_train:
            return transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else: # Validation/Test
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
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L') # Grayscale

        image = self.transform_img(image)
        mask = self.transform_mask(mask)

        return image, mask

def get_image_loaders(cfg):
    """
    Creates and returns the data loaders for pretext (Stage A) training.
    """
    # --- Create the Training Dataset and DataLoader ---
    train_dataset = ImageDataset(
        dataset_names=cfg.Pretext.TRAIN_DATASETS,
        root_path=cfg.DATA_ROOT,
        image_size=cfg.Pretext.IMG_SIZE,
        is_train=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.Pretext.BATCH_SIZE,
        shuffle=True,
        num_workers=4, 
        pin_memory=True
    )
    print(f"Created image train loader with {len(train_dataset)} samples.")

    # --- Create the Validation Dataset and DataLoader ---
    val_loader = None
    if cfg.Pretext.VAL_DATASETS:
        val_dataset = ImageDataset(
            dataset_names=cfg.Pretext.VAL_DATASETS,
            root_path=cfg.DATA_ROOT,
            image_size=cfg.Pretext.IMG_SIZE,
            is_train=False # Set is_train to False for validation
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.Pretext.BATCH_SIZE, # You can use a different batch size for validation if you want
            shuffle=False, # No need to shuffle validation data
            num_workers=4,
            pin_memory=True
        )
        print(f"Created image validation loader with {len(val_dataset)} samples.")

    return train_loader, val_loader