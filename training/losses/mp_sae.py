import torch

from training.losses.base import BaseSaeLoss, SaeForwardOutput
from training.losses.registry import register_loss


@register_loss("mp_sae")
class MpSaeReconstructionLoss(BaseSaeLoss):
    """Reconstruction-only loss for Matching Pursuit SAE."""

    name = "mp_sae"

    def __init__(self, **kwargs) -> None:
        self.config = dict(kwargs)

    def forward(self, x: torch.Tensor, out: SaeForwardOutput) -> torch.Tensor:
        return ((out.x_rec.type(x.dtype) - x) ** 2).sum(dim=-1).mean()


def calc_loss_mp_sae(
    x: torch.Tensor,
    acts: torch.Tensor,
    x_rec: torch.Tensor,
    decoder_weight: torch.Tensor,
    lambda_param: float = 0.0,
    alpha: float = 0.0,
) -> torch.Tensor:
    from training.losses.factory import create_loss

    out = SaeForwardOutput(acts=acts, x_rec=x_rec, decoder_weight=decoder_weight)
    return create_loss("mp_sae")(x, out)
