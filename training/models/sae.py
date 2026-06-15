import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Tuple, Union

from training.models.registry import register_sae


def get_wsd_scheduler(
    optimizer, n_steps, end_lr_factor=0.1, n_warmup_steps=None, percent_cooldown=0.1
):
    """
    See https://www.lighton.ai/lighton-blogs/passing-the-torch-training-a-mamba-model-for-smooth-handover
    """
    if n_warmup_steps is None:
        n_warmup_steps = 0.05 * n_steps

    def lr_lambda(step):
        if step < n_warmup_steps:
            return step / n_warmup_steps
        elif step < (1 - percent_cooldown) * n_steps:
            return 1
        else:
            return 1 - (1 - end_lr_factor) * min(
                (step - (1 - percent_cooldown) * n_steps),
                (1 - percent_cooldown) * n_steps,
            ) / (percent_cooldown * n_steps + 1e-2)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@register_sae("sae")
class SAE(torch.nn.Module):
    """Sparse Autoencoder (SAE)."""

    def __init__(self, in_dim=384, inner_dim=10000, weight_norm_init=0.8, bias_init=0.0, **kwargs):
        self.inner_dim = inner_dim
        self.in_dim = in_dim

        super().__init__()
        self.encoder = torch.nn.Linear(in_dim, inner_dim, bias=True)
        self.act_func = torch.nn.ReLU()
        self.decoder = torch.nn.Linear(inner_dim, in_dim, bias=True)

        self.encoder.bias.data.fill_(bias_init)
        self.decoder.bias.data.fill_(bias_init)
        self.decoder.weight.data = torch.randn_like(self.decoder.weight)
        self.decoder.weight.data = self.decoder.weight.data / \
            torch.norm(self.decoder.weight.data, dim=0) * weight_norm_init
        self.encoder.weight.data = self.decoder.weight.data.clone().T

    def forward(self, x):
        encoded = self.encoder(x)
        encoded = self.act_func(encoded)
        decoded = self.decoder(encoded)
        return encoded, decoded, self.decoder.weight

    def forward_enc(self, x):
        return self.encoder(x)

    @torch.no_grad()
    def get_acts(self, x):
        encoded = self.encoder(x)
        acts = self.act_func(encoded)
        return acts

    def forward_dec(self, x):
        return self.decoder(x)

    @classmethod
    def build_from_config(cls, cfg: Dict[str, Any]) -> "SAE":
        return cls(
            cfg["sae_input_dim"],
            cfg["inner_dim"],
            weight_norm_init=cfg.get("weight_norm_init", 0.3),
        )


@register_sae("mp_sae")
class MatchingPursuitSAE(nn.Module):
    """Sparse Autoencoder trained with a greedy Matching Pursuit encoder."""

    def __init__(
        self,
        in_dim: int,
        inner_dim: int,
        mp_threshold: float = 0.1,
        mp_normalize: bool = True,
        **kwargs,
    ):
        super().__init__()

        self.in_dim = in_dim
        self.inner_dim = inner_dim
        self.threshold = mp_threshold

        self.W = nn.Parameter(torch.randn(inner_dim, in_dim))
        if mp_normalize:
            self.W.data = F.normalize(self.W.data, p=2, dim=1)

    def _pursuit(
        self,
        x: torch.Tensor,
        return_activation_steps: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        residual = x.clone()
        batch_size = x.shape[0]
        device = x.device

        z = torch.zeros(batch_size, self.inner_dim, device=device, dtype=x.dtype)
        prev_support = torch.zeros_like(z, dtype=torch.bool)
        done = torch.zeros(batch_size, dtype=torch.bool, device=device)
        activation_steps = None
        if return_activation_steps:
            activation_steps = torch.full(
                (batch_size, self.inner_dim),
                0,
                device=device,
                dtype=torch.int32,
            )
        step_idx = 1

        while not done.all():
            WTr = torch.relu(residual @ self.W.T)
            values, indices = torch.max(WTr, dim=1, keepdim=True)

            z_ = torch.zeros_like(z)
            z_.scatter_(1, indices, values)
            z = torch.where(done.unsqueeze(1), z, z + z_)

            if activation_steps is not None:
                should_write = ((~done).unsqueeze(1) & (values > 0)).squeeze(1)
                if should_write.any():
                    row_idx = torch.nonzero(should_write, as_tuple=False).squeeze(1)
                    col_idx = indices[row_idx, 0]
                    activation_steps[row_idx, col_idx] = step_idx

            update = torch.matmul(z_, self.W)
            residual = torch.where(done.unsqueeze(1), residual, residual - update)

            support = z != 0
            converged = (support == prev_support).all(dim=1) | (
                residual.norm(dim=1) < self.threshold
            )
            done = done | converged
            prev_support = support
            step_idx += 1

        x_hat = z @ self.W
        if activation_steps is not None:
            return z, x_hat, activation_steps
        return z, x_hat

    def forward(
        self,
        x: torch.Tensor,
        return_activation_steps: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        if return_activation_steps:
            z, x_hat, activation_steps = self._pursuit(x, return_activation_steps=True)
            return z, x_hat, self.W.mT, activation_steps

        z, x_hat = self._pursuit(x)
        return z, x_hat, self.W.mT

    def forward_enc(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.get_acts(x)
        return z

    def forward_dec(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W

    @torch.no_grad()
    def get_acts(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z, _, activation_steps = self._pursuit(x, return_activation_steps=True)
        return z, activation_steps

    @classmethod
    def build_from_config(cls, cfg: Dict[str, Any]) -> "MatchingPursuitSAE":
        return cls(
            cfg["sae_input_dim"],
            cfg["inner_dim"],
            mp_threshold=cfg.get("mp_threshold", 0.1),
            mp_normalize=cfg.get("mp_normalize", True),
        )
