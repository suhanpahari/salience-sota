# saliency_project/load_dataset.py

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import glob
import config

# Ensure reproducibility
torch.manual_seed(config.RANDOM_SEED)
torch.cuda.manual_seed_all(config.RANDOM_SEED)

class ECSSDDataset(Dataset):
    """ECSSD Saliency Dataset"""
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")  # Grayscale mask

        if self.transform:
            image = self.transform['image'](image)
            mask = self.transform['mask'](mask)

        return image, mask

def get_loaders():
    """Creates and returns train, validation, and test dataloaders."""
    image_paths = sorted(glob.glob(os.path.join(config.DATA_PATH, config.IMAGE_DIR, '*.jpg')))
    mask_paths = sorted(glob.glob(os.path.join(config.DATA_PATH, config.MASK_DIR, '*.png')))

    print("Looking for images in:", os.path.join(config.DATA_PATH, config.IMAGE_DIR))
    print("Looking for masks in:", os.path.join(config.DATA_PATH, config.MASK_DIR))

    if not image_paths or not mask_paths:
        raise FileNotFoundError("Dataset files not found. Check config.py paths.")

    # First split: train and temp (val + test)
    train_img, temp_img, train_mask, temp_mask = train_test_split(
        image_paths, mask_paths, test_size=(1 - config.SPLIT_RATIOS['train']),
        random_state=config.RANDOM_SEED
    )

    # Second split: val and test from temp
    relative_test_size = config.SPLIT_RATIOS['test'] / (config.SPLIT_RATIOS['val'] + config.SPLIT_RATIOS['test'])
    val_img, test_img, val_mask, test_mask = train_test_split(
        temp_img, temp_mask, test_size=relative_test_size, random_state=config.RANDOM_SEED
    )

    # Transformations
    train_transforms = {
        'image': transforms.Compose([
            transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
            transforms.GaussianBlur(kernel_size=(3, 7), sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'mask': transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE, interpolation=Image.NEAREST),
            transforms.ToTensor()  # outputs in [0,1] for BCE loss
        ])
    }

    val_test_transforms = {
        'image': transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'mask': transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE, interpolation=Image.NEAREST),
            transforms.ToTensor()
        ])
    }

    train_dataset = ECSSDDataset(train_img, train_mask, transform=train_transforms)
    val_dataset = ECSSDDataset(val_img, val_mask, transform=val_test_transforms)
    test_dataset = ECSSDDataset(test_img, test_mask, transform=val_test_transforms)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    print(f"Dataset splits: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    # Test the loader
    train_loader, _, _ = get_loaders()
    img, mask = next(iter(train_loader))
    print(f"Image batch shape: {img.shape}")
    print(f"Mask batch shape: {mask.shape}")
