import torch
import torch.nn.functional as F

from training.losses.base import BaseSaeLoss, SaeForwardOutput
from training.losses.registry import register_loss


@register_loss("sae")
class SaeSparsityLoss(BaseSaeLoss):
    """MSE reconstruction + scaled L1 sparsity penalty."""

    name = "sae"

    def __init__(
        self,
        lambda_param: float = 5.0,
        aux_alpha: float = 0.0,
        **kwargs,
    ) -> None:
        self.lambda_param = lambda_param
        self.aux_alpha = aux_alpha
        self.config = dict(kwargs)

    def forward(self, x: torch.Tensor, out: SaeForwardOutput) -> torch.Tensor:
        if out.decoder_weight is None:
            raise ValueError("SaeSparsityLoss requires decoder_weight in SaeForwardOutput")
        l_recon = F.mse_loss(out.x_rec.type(x.dtype), x)
        l_sparse = (
            torch.sum(out.acts * torch.norm(out.decoder_weight, dim=0)) * self.lambda_param
        )
        return l_recon + l_sparse


def calc_loss_sae(
    x: torch.Tensor,
    acts: torch.Tensor,
    x_rec: torch.Tensor,
    decoder_weight: torch.Tensor,
    lambda_param: float = 5.0,
    alpha: float = 0.0,
) -> torch.Tensor:
    from training.losses.factory import create_loss

    out = SaeForwardOutput(acts=acts, x_rec=x_rec, decoder_weight=decoder_weight)
    return create_loss("sae", lambda_param=lambda_param, aux_alpha=alpha)(x, out)
