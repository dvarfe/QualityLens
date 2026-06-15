from typing import Any, Dict

import torch
import pyiqa  # type: ignore

from training.constants import TIMM_DATASET
from training.iqa_backends.base import BaseIqaBackend, HookContext
from training.iqa_backends.registry import register_iqa_backend


@register_iqa_backend("maniqa")
class ManiqaBackend(BaseIqaBackend):
    metric_name = "maniqa"
    default_dataset = TIMM_DATASET
    default_non_dist_prob = 0.0

    def add_layer_args(self, parser) -> None:
        parser.add_argument(
            "--swin-num",
            type=int,
            default=2,
            choices=[1, 2],
            help="Which SwinTransformer to hook: 1 or 2.",
        )
        parser.add_argument(
            "--layer-num",
            type=int,
            default=1,
            choices=[0, 1],
            help="BasicLayer index inside the chosen SwinTransformer.",
        )

    def create_model(self, device, dtype: torch.dtype, args: Any = None):
        model = pyiqa.create_metric(
            self.metric_name,
            as_loss=False,
            device=device,
            loss_reduction="none",
            test_sample=1,
        )
        model.to(device, dtype=dtype)
        return model

    def _target_layer(self, model, args: Any):
        return getattr(model.net, f"swintransformer{args.swin_num}").layers[args.layer_num]

    def infer_input_dim(self, model, device, dtype: torch.dtype, args: Any) -> int:
        mock_tensor = self._mock_input(device, dtype, args.crop_size)
        layer_shape = [None]

        def hook_fn(_module, _inp, out):
            layer_shape[0] = out.detach().reshape(-1, out.shape[-1]).shape

        handle = self._target_layer(model, args).register_forward_hook(hook_fn)
        with torch.no_grad():
            model(mock_tensor)
        handle.remove()
        return layer_shape[0][1]

    def register_hook(self, model, args: Any) -> HookContext:
        layer_name = f"maniqa_swintransformer{args.swin_num}_layers_{args.layer_num}"
        activations: dict = {}

        def get_activation(name):
            def hook(_module, _inp, out):
                activations[name] = out.detach().reshape(-1, out.shape[-1])

            return hook

        handle = self._target_layer(model, args).register_forward_hook(
            get_activation(layer_name)
        )
        return HookContext(handle=handle, activations=activations, layer_name=layer_name)

    def sae_config_fields(self, args: Any, sae_input_dim: int, inner_dim: int) -> Dict[str, Any]:
        return {
            "iqa_metric": self.metric_name,
            "swin_num": args.swin_num,
            "layer_num": args.layer_num,
            "scaling_factor": args.scaling_factor,
            "sae_type": args.sae_type,
            "sae_input_dim": sae_input_dim,
            "inner_dim": inner_dim,
            "weight_norm_init": args.weight_norm_init,
            "mp_threshold": args.mp_threshold,
            "mp_normalize": bool(args.mp_normalize),
        }

    def tracker_config(self, args: Any, layer_name: str) -> Dict[str, Any]:
        base = super().tracker_config(args, layer_name)
        base.update({"swin_num": args.swin_num, "layer_num": args.layer_num})
        return base

    def hyperparams_fields(self, args: Any) -> Dict[str, Any]:
        return {"swin_num": args.swin_num, "layer_num": args.layer_num}
