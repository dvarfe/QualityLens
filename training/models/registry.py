"""SAE model registry."""

from __future__ import annotations

from typing import Any, Dict, Type

import torch.nn as nn

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}


def register_sae(name: str):
    """Register an SAE architecture class under ``name``."""

    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:
        if name in MODEL_REGISTRY:
            raise ValueError(f"SAE model {name!r} is already registered as {MODEL_REGISTRY[name]!r}")
        MODEL_REGISTRY[name] = cls
        cls.sae_type_name = name  # type: ignore[attr-defined]
        return cls

    return decorator


import training.models.sae  # noqa: F401


def get_sae_model(sae_type: str) -> Type[nn.Module]:
    if sae_type not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown sae_type={sae_type!r}; expected one of {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[sae_type]


def build_sae_from_config(cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate a registered SAE from a ``sae_config.json``-style dict."""
    sae_type = cfg.get("sae_type", "sae")
    model_cls = get_sae_model(sae_type)
    build_from_config = getattr(model_cls, "build_from_config", None)
    if build_from_config is None:
        raise TypeError(f"{model_cls.__name__} must implement build_from_config(cfg)")
    return build_from_config(cfg)
