from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class SaeForwardOutput:
    """Tensors produced by a single SAE forward pass."""

    acts: torch.Tensor
    x_rec: torch.Tensor
    decoder_weight: torch.Tensor | None = None


class BaseSaeLoss(ABC):
    """Common interface for SAE training losses."""

    name: str

    @abstractmethod
    def forward(self, x: torch.Tensor, out: SaeForwardOutput) -> torch.Tensor:
        """Compute scalar loss for a batch."""

    def __call__(self, x: torch.Tensor, out: SaeForwardOutput) -> torch.Tensor:
        return self.forward(x, out)
