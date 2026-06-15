from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import torch
from PIL import Image
from torch.utils.hooks import RemovableHandle


@dataclass
class HookContext:
    """Result of registering an activation hook on an IQA model."""

    handle: RemovableHandle
    activations: dict
    layer_name: str


class BaseIqaBackend(ABC):
    """Model-specific configuration and hook logic for SAE training."""

    metric_name: str
    default_dataset: str
    default_crop_size: int = 224
    default_batch_size: int = 32
    default_downscale_factor: int = 2
    default_non_dist_prob: float = 0.9
    default_iqa_weight_type: str = "fp32"
    mock_channels: int = 3

    @abstractmethod
    def add_layer_args(self, parser) -> None:
        """Register model-specific CLI arguments."""

    @abstractmethod
    def create_model(self, device, dtype: torch.dtype, args: Any = None) -> torch.nn.Module:
        """Load the IQA model."""

    @abstractmethod
    def infer_input_dim(self, model, device, dtype: torch.dtype, args: Any) -> int:
        """Run a dummy forward pass to determine SAE input dimension."""

    @abstractmethod
    def register_hook(self, model, args: Any) -> HookContext:
        """Register forward hook and return activation storage."""

    @abstractmethod
    def sae_config_fields(self, args: Any, sae_input_dim: int, inner_dim: int) -> Dict[str, Any]:
        """Fields written to sae_config.json."""

    def layer_kwargs(self, args: Any) -> Dict[str, Any]:
        """Keyword arguments passed to infer_input_dim / register_hook."""
        return {}

    def tracker_config(self, args: Any, layer_name: str) -> Dict[str, Any]:
        """Extra fields for experiment tracker config."""
        return {"iqa_metric": self.metric_name, "layer_name": layer_name}

    def hyperparams_fields(self, args: Any) -> Dict[str, Any]:
        """Extra hyperparameter log fields."""
        return {}

    def training_preprocessing(self, args: Any) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return image preprocessing passed to the training dataset at construction."""
        from training.iqa_backends.preprocessing import random_resize_crop

        return random_resize_crop(args.crop_size, args.downscale_factor)

    def inference_img_preprocessing(
        self,
        crop_size: int,
        *,
        downscale_factor: Optional[int] = None,
    ) -> Callable[[Image.Image], torch.Tensor]:
        """Deterministic preprocessing for inference, heatmaps, and visualization."""
        from training.iqa_backends.preprocessing import center_crop_to_tensor

        return center_crop_to_tensor(
            crop_size,
            downscale_factor=downscale_factor
            if downscale_factor is not None
            else self.default_downscale_factor,
        )

    def apply_backend_defaults(self, args: Any) -> None:
        """Fill unset CLI defaults from backend presets."""
        if getattr(args, "crop_size", None) is None:
            args.crop_size = self.default_crop_size
        if getattr(args, "batch_size", None) is None:
            args.batch_size = self.default_batch_size
        if getattr(args, "downscale_factor", None) is None:
            args.downscale_factor = self.default_downscale_factor
        if getattr(args, "non_dist_prob", None) is None:
            args.non_dist_prob = str(self.default_non_dist_prob)
        if getattr(args, "iqa_model_weight_type", None) is None:
            args.iqa_model_weight_type = self.default_iqa_weight_type
        if getattr(args, "dataset_name", None) is None:
            args.dataset_name = self.default_dataset

    def _mock_input(
        self,
        device,
        dtype: torch.dtype,
        crop_size: int,
        channels: Optional[int] = None,
    ) -> torch.Tensor:
        channels = channels or self.mock_channels
        return torch.clip(
            torch.randn([1, channels, crop_size, crop_size], dtype=dtype).to(device),
            0,
            1,
        )
