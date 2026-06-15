"""HuggingFace image dataset loading shared by registered builders."""

from __future__ import annotations

import random
from typing import Callable, Optional, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from training.aug_utils.utils_data import distort_images
from training.data.base import BaseDatasetBuilder, TrainingDataConfig


def collate_fn(data):
    images = torch.stack([example["image"] for example in data])
    images = torch.clamp(images, 0, 1)
    return {"images": images}


class DeepFeaturesDataset(Dataset):
    def __init__(
        self,
        data_source,
        preprocess: Callable[[torch.Tensor], torch.Tensor],
        prestine_prob: float = 0.9,
        image_field: str = "jpg",
    ):
        self.data = data_source
        self.preprocess = preprocess
        self.prestine_prob = prestine_prob
        self.to_tensor = transforms.ToTensor()
        self.image_field = image_field

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        raw_image = item[self.image_field].convert("RGB")
        raw_image = self.preprocess(self.to_tensor(raw_image))
        if random.random() > self.prestine_prob:
            try:
                raw_image = distort_images(raw_image.clone())[0]
            except Exception as e:
                print(f"[Warning] Degradation operation failed due to {e}!")

        return {"image": raw_image}


class HuggingFaceImageDatasetBuilder(BaseDatasetBuilder):
    """Load images from HuggingFace datasets and wrap them for SAE training."""

    image_field: str = "jpg"
    streaming: bool = False
    max_samples: Optional[int] = None
    cache_dir: str = "./datasets/"

    def _load_data_source(self, config: TrainingDataConfig):
        if self.streaming:
            ds = load_dataset(
                self.dataset_name,
                split=config.split,
                streaming=True,
                cache_dir="./datasets/",
            )
            return list(ds.take(self.max_samples or 10))

        ds = load_dataset(
            self.dataset_name,
            split=config.split,
            cache_dir=self.cache_dir,
            token=config.token,
        )
        if self.max_samples is not None:
            ds = ds.select(range(min(self.max_samples, len(ds))))
        return ds

    def create_dataloaders(
        self, config: TrainingDataConfig
    ) -> Tuple[DataLoader, DataLoader]:
        data_source = self._load_data_source(config)
        image_field = "image" if self.image_field == "jpg" and self.streaming else self.image_field
        dataset = DeepFeaturesDataset(
            data_source,
            preprocess=config.preprocess,
            prestine_prob=config.prestine_prob,
            image_field=image_field,
        )

        train_size = int(config.train_frac * len(dataset))
        test_size = len(dataset) - train_size
        train_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, test_size]
        )
        loader_kwargs = {
            "batch_size": config.batch_size,
            "num_workers": config.num_workers,
            "collate_fn": collate_fn,
        }
        dataloader_train = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
        dataloader_test = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
        return dataloader_train, dataloader_test
