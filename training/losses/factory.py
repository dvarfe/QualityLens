"""Factory helpers for constructing registered SAE losses."""

from __future__ import annotations

from typing import Callable

from training.losses.base import BaseSaeLoss, SaeForwardOutput
from training.losses.registry import get_loss_class


def create_loss(loss_type: str, **kwargs) -> BaseSaeLoss:
    """Instantiate a registered loss by name.

    Examples
    --------
    >>> loss = create_loss("sae")
    >>> loss = SaeSparsityLoss()  # equivalent manual construction
    """
    loss_cls = get_loss_class(loss_type)
    return loss_cls(**kwargs)


def get_loss(loss_type: str, **kwargs) -> BaseSaeLoss:
    """Alias for :func:`create_loss`."""
    return create_loss(loss_type, **kwargs)


def get_loss_fn(loss_type: str, **kwargs) -> Callable:
    """Return a callable with the legacy unpacked-forward signature."""
    loss = create_loss(loss_type, **kwargs)

    def fn(x, acts, x_rec, decoder_weight):
        out = SaeForwardOutput(acts=acts, x_rec=x_rec, decoder_weight=decoder_weight)
        return loss(x, out)

    return fn
