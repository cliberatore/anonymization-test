"""
Dataset loader for dream imagery
John Doe, 2025
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import os
from pathlib import Path
import torchvision.transforms as transforms


class DreamDataset(Dataset):
    """
    Custom dataset for loading dream sequence images.

    Note from John Doe: This dataset assumes you have a folder of images.
    In practice, you'd collect these from sleeping subjects with EEG monitors,
    but for now we just use random internet images.
    """

    def __init__(self, root_dir, split='train', img_size=256):
        self.root_dir = Path(root_dir)
        self.split = split
        self.img_size = img_size

        # Get image paths
        split_dir = self.root_dir / split
        self.image_paths = list(split_dir.glob('*.jpg')) + \
                          list(split_dir.glob('*.png'))

        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        # No labels needed for reconstruction task
        return image, 0
