"""Loss registry with decorator-based registration."""

from __future__ import annotations

from typing import Dict, Type

from training.losses.base import BaseSaeLoss

LOSS_REGISTRY: Dict[str, Type[BaseSaeLoss]] = {}


def register_loss(name: str):
    """Register a loss class under ``name``."""

    def decorator(cls: Type[BaseSaeLoss]) -> Type[BaseSaeLoss]:
        if name in LOSS_REGISTRY:
            raise ValueError(
                f"Loss {name!r} is already registered as {LOSS_REGISTRY[name]!r}"
            )
        LOSS_REGISTRY[name] = cls
        cls.loss_type_name = name  # type: ignore[attr-defined]
        if not getattr(cls, "name", None):
            cls.name = name
        return cls

    return decorator


import training.losses.mp_sae  # noqa: F401
import training.losses.sae  # noqa: F401


def get_loss_class(loss_type: str) -> Type[BaseSaeLoss]:
    if loss_type not in LOSS_REGISTRY:
        raise KeyError(
            f"Unknown loss_type={loss_type!r}; expected one of {list(LOSS_REGISTRY)}"
        )
    return LOSS_REGISTRY[loss_type]
