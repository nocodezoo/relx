"""Synthetic training pair generator — property images + LTX teacher labels."""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Callable
import os
from pathlib import Path
from PIL import Image
import random


class PropertyImageDataset(Dataset):
    """
    Dataset of property listing images for training RELX.
    Images sourced from listing_factory (v3.vybord.com) or local directory.
    """

    def __init__(
        self,
        image_dir: str,
        transform: Optional[Callable] = None,
        extensions: tuple = (".jpg", ".jpeg", ".png", ".webp"),
    ):
        self.image_dir = Path(image_dir)
        self.extensions = extensions
        self.transform = transform

        # Scan for images
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(self.image_dir.rglob(f"*{ext}"))

        print(f"Found {len(self.image_paths)} property images in {image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "path": str(img_path),
        }


class SyntheticPairDataset(Dataset):
    """
    Dataset that generates synthetic training pairs:
    (property_image + motion_vector) → (LTX_teacher_video_frames)
    """

    def __init__(
        self,
        property_dataset: PropertyImageDataset,
        teacher_model,  # TeacherModel instance
        motion_sampler: Callable,
        num_frames: int = 8,
        cache_dir: Optional[str] = None,
    ):
        self.property_dataset = property_dataset
        self.teacher_model = teacher_model
        self.motion_sampler = motion_sampler
        self.num_frames = num_frames
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def __len__(self) -> int:
        return len(self.property_dataset)

    def __getitem__(self, idx: int) -> dict:
        # Get property image
        item = self.property_dataset[idx]
        image = item["image"]  # Already a tensor
        path = item["path"]

        # Sample random motion
        motion = self.motion_sampler()

        # Check cache
        cache_key = f"{Path(path).stem}_{hash(str(motion))}.pt"
        if self.cache_dir:
            cached = self.cache_dir / cache_key
            if cached.exists():
                target_frames = torch.load(cached)
                return {
                    "image": image,
                    "motion": motion,
                    "target_frames": target_frames,
                }

        # Generate teacher output (LTX)
        # For efficiency in MVP, use a pre-computed teacher lookup
        # Full implementation: teacher_model.generate(image, motion)
        # For MVP: use placeholder (will be replaced in training loop)
        target_frames = torch.zeros(self.num_frames, 3, 512, 512)

        return {
            "image": image,
            "motion": motion,
            "target_frames": target_frames,
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
    **kwargs
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **kwargs
    )