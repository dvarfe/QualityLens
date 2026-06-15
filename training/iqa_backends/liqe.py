from typing import Any, Dict

import torch
import pyiqa  # type: ignore

from training.constants import TIMM_DATASET
from training.iqa_backends.base import BaseIqaBackend, HookContext
from training.iqa_backends.registry import register_iqa_backend


def _get_target_layer(model, layer_num: int):
    return model.net.clip_model.visual.transformer.resblocks[layer_num]


def _flatten_activation(out: torch.Tensor) -> torch.Tensor:
    out_detached = out.detach()
    if out_detached.ndim == 4:
        return out_detached.permute(0, 2, 3, 1).flatten(start_dim=0, end_dim=-2)
    if out_detached.ndim == 3:
        return out_detached.permute(1, 0, 2).reshape(-1, out_detached.shape[-1])
    raise ValueError(f"Unsupported LIQE activation ndim={out_detached.ndim}")


@register_iqa_backend("liqe")
class LiqeBackend(BaseIqaBackend):
    metric_name = "liqe"
    default_dataset = TIMM_DATASET
    default_variant = "liqe"

    def add_layer_args(self, parser) -> None:
        parser.add_argument(
            "--layer-num",
            type=int,
            default=11,
            help="CLIP ViT resblock index to extract activations from.",
        )
        parser.add_argument(
            "--liqe-variant",
            type=str,
            default="liqe",
            choices=["liqe", "liqe_mix"],
            help="LIQE model variant.",
        )

    def create_model(self, device, dtype: torch.dtype, args: Any = None):
        variant = args.liqe_variant if args is not None else self.default_variant
        model = pyiqa.create_metric(
            variant, as_loss=False, device=device, loss_reduction="none"
        )
        model.to(device, dtype=dtype)
        if args is not None:
            self._truncate_layers(model, args.layer_num)
        return model

    def _truncate_layers(self, model, layer_num: int) -> None:
        num_visual_layers = len(model.net.clip_model.visual.transformer.resblocks)
        for i in range(layer_num + 1, num_visual_layers):
            model.net.clip_model.visual.transformer.resblocks[i] = torch.nn.Identity()

    def infer_input_dim(self, model, device, dtype: torch.dtype, args: Any) -> int:
        mock_tensor = self._mock_input(device, dtype, args.crop_size)
        layer_shape = [mock_tensor.shape]

        def hook_fn(_module, _inp, out):
            layer_shape[0] = _flatten_activation(out).shape

        handle = _get_target_layer(model, args.layer_num).register_forward_hook(hook_fn)
        with torch.no_grad():
            model(mock_tensor)
        handle.remove()
        return layer_shape[0][1]

    def register_hook(self, model, args: Any) -> HookContext:
        layer_name = f"liqe_resblock_{args.layer_num}"
        activations: dict = {}

        def get_activation(name):
            def hook(_module, _inp, out):
                activations[name] = _flatten_activation(out)

            return hook

        handle = _get_target_layer(model, args.layer_num).register_forward_hook(
            get_activation(layer_name)
        )
        return HookContext(handle=handle, activations=activations, layer_name=layer_name)

    def sae_config_fields(self, args: Any, sae_input_dim: int, inner_dim: int) -> Dict[str, Any]:
        return {
            "iqa_metric": args.liqe_variant,
            "layer_num": args.layer_num,
            "liqe_variant": args.liqe_variant,
            "scaling_factor": args.scaling_factor,
            "sae_type": args.sae_type,
            "sae_input_dim": sae_input_dim,
            "inner_dim": inner_dim,
            "weight_norm_init": args.weight_norm_init,
            "mp_threshold": args.mp_threshold,
            "mp_normalize": bool(args.mp_normalize),
        }

    def hyperparams_fields(self, args: Any) -> Dict[str, Any]:
        return {"layer_num": args.layer_num, "liqe_variant": args.liqe_variant}


@register_iqa_backend("liqe_mix")
class LiqeMixBackend(LiqeBackend):
    metric_name = "liqe_mix"
    default_variant = "liqe_mix"

    def apply_backend_defaults(self, args: Any) -> None:
        super().apply_backend_defaults(args)
        args.liqe_variant = "liqe_mix"

