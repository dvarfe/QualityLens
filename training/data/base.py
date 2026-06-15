from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
from torch.utils.data import DataLoader


@dataclass
class TrainingDataConfig:
    """Shared settings for building train/test dataloaders."""

    split: str
    prestine_prob: float
    preprocess: Callable[[torch.Tensor], torch.Tensor]
    train_frac: float
    batch_size: int
    num_workers: int
    token: Optional[str] = None


class BaseDatasetBuilder(ABC):
    """Build train/test dataloaders for a registered dataset source."""

    dataset_name: str

    @abstractmethod
    def create_dataloaders(
        self, config: TrainingDataConfig
    ) -> Tuple[DataLoader, DataLoader]:
        """Create train and eval dataloaders."""
