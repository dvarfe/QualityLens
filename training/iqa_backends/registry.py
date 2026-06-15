"""IQA backend registry."""

from __future__ import annotations

from typing import Dict, Type

from training.iqa_backends.base import BaseIqaBackend

IQA_BACKEND_REGISTRY: Dict[str, BaseIqaBackend] = {}


def register_iqa_backend(name: str):
    """Register an IQA backend under ``name``."""

    def decorator(cls: Type[BaseIqaBackend]) -> Type[BaseIqaBackend]:
        if name in IQA_BACKEND_REGISTRY:
            raise ValueError(
                f"IQA backend {name!r} is already registered as {IQA_BACKEND_REGISTRY[name]!r}"
            )
        IQA_BACKEND_REGISTRY[name] = cls()
        cls.iqa_model_name = name  # type: ignore[attr-defined]
        return cls

    return decorator


import training.iqa_backends.arniqa  # noqa: F401
import training.iqa_backends.liqe  # noqa: F401
import training.iqa_backends.maniqa  # noqa: F401
import training.iqa_backends.qalign  # noqa: F401
import training.iqa_backends.topiq  # noqa: F401


def get_iqa_backend(iqa_model: str) -> BaseIqaBackend:
    key = iqa_model.lower()
    if key not in IQA_BACKEND_REGISTRY:
        raise KeyError(
            f"Unknown iqa_model={iqa_model!r}; expected one of {list(IQA_BACKEND_REGISTRY)}"
        )
    return IQA_BACKEND_REGISTRY[key]
