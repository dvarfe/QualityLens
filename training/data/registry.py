"""Dataset builder registry with decorator-based registration."""

from __future__ import annotations

from typing import Dict, Type

from training.data.base import BaseDatasetBuilder, TrainingDataConfig

DATASET_REGISTRY: Dict[str, BaseDatasetBuilder] = {}


def register_dataset(name: str):
    """Register a dataset builder under ``name``."""

    def decorator(cls: Type[BaseDatasetBuilder]) -> Type[BaseDatasetBuilder]:
        if name in DATASET_REGISTRY:
            raise ValueError(
                f"Dataset {name!r} is already registered as {DATASET_REGISTRY[name]!r}"
            )
        builder = cls()
        builder.dataset_name = name
        DATASET_REGISTRY[name] = builder
        return cls

    return decorator


import training.data.benj_wds  # noqa: F401
import training.data.timm_wds  # noqa: F401


def get_dataset_builder(dataset_name: str) -> BaseDatasetBuilder:
    if dataset_name not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset_name={dataset_name!r}; expected one of {list(DATASET_REGISTRY)}"
        )
    return DATASET_REGISTRY[dataset_name]


def create_training_dataloaders(dataset_name: str, config: TrainingDataConfig):
    return get_dataset_builder(dataset_name).create_dataloaders(config)
