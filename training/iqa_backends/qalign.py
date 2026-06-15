from typing import Any, Dict, Optional

import torch
from torchvision import transforms

from analysis.qalign_utils import (
    create_qalign_model,
    flatten_blc_drop_cls,
    get_visual_abstractor,
    qalign_image_transform,
)
from training.constants import TIMM_DATASET
from training.iqa_backends.base import BaseIqaBackend, HookContext
from training.iqa_backends.registry import register_iqa_backend

MODEL_NAME = "q-future/one-align"
FIXED_CROP_SIZE = 448


@register_iqa_backend("qalign")
class QalignBackend(BaseIqaBackend):
    metric_name = "qalign"
    default_dataset = TIMM_DATASET
    default_crop_size = FIXED_CROP_SIZE
    default_batch_size = 8
    default_downscale_factor = 1
    default_non_dist_prob = 1.0
    default_iqa_weight_type = "fp16"

    def add_layer_args(self, parser) -> None:
        pass

    def create_model(self, device, dtype: torch.dtype, args: Any = None):
        return create_qalign_model(device)

    def infer_input_dim(self, model, device, dtype: torch.dtype, args: Any) -> int:
        mock_tensor = self._mock_input(device, dtype, args.crop_size)
        layer_shape: list = [None]

        def hook_fn(_module, _inp, out):
            layer_shape[0] = flatten_blc_drop_cls(out.last_hidden_state.detach()).shape

        target_layer = get_visual_abstractor(model)
        handle = target_layer.register_forward_hook(hook_fn)
        with torch.no_grad():
            model(mock_tensor)
        handle.remove()
        return layer_shape[0][1]

    def register_hook(self, model, args: Any) -> HookContext:
        layer_name = "visual_abstractor"
        activations: dict = {}

        def get_activation(name):
            def hook(_module, _inp, out):
                activations[name] = flatten_blc_drop_cls(out.last_hidden_state.detach())

            return hook

        target_layer = get_visual_abstractor(model)
        handle = target_layer.register_forward_hook(get_activation(layer_name))
        return HookContext(handle=handle, activations=activations, layer_name=layer_name)

    def sae_config_fields(self, args: Any, sae_input_dim: int, inner_dim: int) -> Dict[str, Any]:
        return {
            "iqa_metric": self.metric_name,
            "model_name": MODEL_NAME,
            "crop_size": FIXED_CROP_SIZE,
            "downscale_factor": args.downscale_factor,
            "scaling_factor": args.scaling_factor,
            "sae_type": args.sae_type,
            "sae_input_dim": sae_input_dim,
            "inner_dim": inner_dim,
            "weight_norm_init": args.weight_norm_init,
            "mp_threshold": args.mp_threshold,
            "mp_normalize": bool(args.mp_normalize),
        }

    def apply_backend_defaults(self, args: Any) -> None:
        super().apply_backend_defaults(args)
        args.crop_size = FIXED_CROP_SIZE

    def training_preprocessing(self, args: Any):
        return qalign_image_transform(args.crop_size)

    def inference_img_preprocessing(self, crop_size: int, *, downscale_factor: Optional[int] = None):
        transform = qalign_image_transform(crop_size)

        def preprocess(image: Image.Image) -> torch.Tensor:
            tensor = transforms.ToTensor()(image.convert("RGB"))
            return transform(tensor)

        return preprocess

    def tracker_config(self, args: Any, layer_name: str) -> Dict[str, Any]:
        base = super().tracker_config(args, layer_name)
        base["model_name"] = MODEL_NAME
        return base

    def hyperparams_fields(self, args: Any) -> Dict[str, Any]:
        return {"model_name": MODEL_NAME, "vision_only_mode": True}
