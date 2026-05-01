"""
Dataset loaders for DyFormer-FER
Supports: DFEW (5-fold), FERV39K (all-scenes)
"""

import os
import glob
import csv
import random
import numpy as np
import PIL.Image as Image
import torchvision
from torch.utils import data

from .video_transform import (
    GroupRandomSizedCrop, GroupRandomHorizontalFlip,
    GroupColorJitter, GroupResize, Stack, ToTorchFormatTensor,
)


class DFEWDataset(data.Dataset):
    """
    DFEW dataset loader with uniform + random temporal sampling.
    """

    def __init__(self, args, mode: str):
        self.args       = args
        self.mode       = mode
        self.path       = args.train_dataset if mode == "train" else args.test_dataset
        self.num_frames = args.num_frames
        self.image_size = args.crop_size
        self.transform  = self._get_transform()
        self.data       = self._get_data()

    def _get_data(self):
        npy_path = self.path.replace(".csv", ".npy")
        if os.path.exists(npy_path):
            return np.load(npy_path, allow_pickle=True)

        full_data = []
        with open(self.path, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                path     = row[0].zfill(5)
                emotion  = int(row[1]) - 1
                full_path = os.path.join(self.args.data_root, "DFEW",
                                         "Clip", "clip_224×224", path)
                frames   = sorted(glob.glob(os.path.join(full_path, "*.jpg")))
                if frames:
                    full_data.append({
                        "path":      frames,
                        "emotion":   emotion,
                        "num_frames": len(frames),
                    })

        np.save(npy_path, full_data)
        return full_data

    def _get_transform(self):
        if self.mode == "train":
            return torchvision.transforms.Compose([
                GroupRandomSizedCrop(self.image_size),
                GroupRandomHorizontalFlip(),
                GroupColorJitter(self.args.color_jitter),
                Stack(),
                ToTorchFormatTensor(),
            ])
        return torchvision.transforms.Compose([
            GroupResize(self.image_size),
            Stack(),
            ToTorchFormatTensor(),
        ])

    def __getitem__(self, index):
        item   = self.data[index]
        frames = item["path"]
        N      = len(frames)

        selected = []
        for i in range(self.num_frames):
            idx = int(N * i / self.num_frames)
            if self.args.random_sample:
                idx = min(N - 1, idx + int(random.random() * self.num_frames))
            selected.append(frames[idx])

        imgs = [Image.open(p).convert("RGB") for p in selected]
        imgs = self.transform(imgs)
        import torch
        imgs = imgs.reshape(-1, 3, self.image_size, self.image_size)
        return imgs, item["emotion"]

    def __len__(self):
        return len(self.data)


class FERV39KDataset(DFEWDataset):
    """
    FERV39K dataset loader — inherits DFEWDataset with a different
    CSV format and directory structure.
    """

    def _get_data(self):
        npy_path = self.path.replace(".csv", ".npy")
        if os.path.exists(npy_path):
            return np.load(npy_path, allow_pickle=True)

        full_data = []
        with open(self.path, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                rel_path = row[0]
                emotion  = int(row[1])
                full_path = os.path.join(self.args.data_root, rel_path)
                frames   = sorted(glob.glob(os.path.join(full_path, "*.png")))
                if not frames:
                    frames = sorted(glob.glob(os.path.join(full_path, "*.jpg")))
                if frames:
                    full_data.append({
                        "path": frames, "emotion": emotion,
                        "num_frames": len(frames),
                    })

        np.save(npy_path, full_data)
        return full_data


def create_dataloader(args, mode: str):
    """Factory: returns DataLoader for specified dataset and mode."""
    import torch
    dataset_map = {
        "DFEW":    DFEWDataset,
        "FERV39K": FERV39KDataset,
    }
    cls = dataset_map.get(args.dataset, DFEWDataset)
    ds  = cls(args, mode)

    return torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(mode == "train"),
        num_workers=args.workers,
        pin_memory=True,
        drop_last=(mode == "train"),
    )
