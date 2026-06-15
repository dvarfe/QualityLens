from typing import Any, Dict, Tuple

import torch
import pyiqa  # type: ignore

from training.constants import TIMM_DATASET
from training.iqa_backends.base import BaseIqaBackend, HookContext
from training.iqa_backends.registry import register_iqa_backend


@register_iqa_backend("arniqa-kadid")
class ArniqaBackend(BaseIqaBackend):
    metric_name = "arniqa-kadid"
    default_dataset = TIMM_DATASET
    mock_channels = 1

    def add_layer_args(self, parser) -> None:
        parser.add_argument(
            "--layer-num",
            type=int,
            default=8,
            help="Encoder layer index to extract activations from.",
        )

    def create_model(self, device, dtype: torch.dtype, args: Any = None):
        model = pyiqa.create_metric(
            self.metric_name, as_loss=False, device=device, loss_reduction="none"
        )
        model.to(device, dtype=dtype)
        return model

    def infer_input_dim(self, model, device, dtype: torch.dtype, args: Any) -> int:
        mock_tensor = self._mock_input(device, dtype, args.crop_size, channels=1)
        layer_shape = [mock_tensor.shape]

        def hook_fn(_module, _inp, out):
            layer_shape[0] = out.shape

        handle = model.net.encoder[args.layer_num].register_forward_hook(hook_fn)
        with torch.no_grad():
            model(mock_tensor)
        handle.remove()
        shape = layer_shape[0]
        return shape[0] if len(shape) == 3 else shape[1]

    def register_hook(self, model, args: Any) -> HookContext:
        layer_name = f"encoder_{args.layer_num}"
        activations: dict = {}

        def get_activation(name):
            def hook(_module, _inp, out):
                tensor_permuted = out.detach().permute(0, 2, 3, 1)
                activations[name] = tensor_permuted.flatten(start_dim=0, end_dim=-2)

            return hook

        handle = model.net.encoder[args.layer_num].register_forward_hook(
            get_activation(layer_name)
        )
        return HookContext(handle=handle, activations=activations, layer_name=layer_name)

    def sae_config_fields(self, args: Any, sae_input_dim: int, inner_dim: int) -> Dict[str, Any]:
        return {
            "iqa_metric": self.metric_name,
            "layer_num": args.layer_num,
            "scaling_factor": args.scaling_factor,
            "sae_type": args.sae_type,
            "sae_input_dim": sae_input_dim,
            "inner_dim": inner_dim,
            "weight_norm_init": args.weight_norm_init,
            "mp_threshold": args.mp_threshold,
            "mp_normalize": bool(args.mp_normalize),
        }

    def hyperparams_fields(self, args: Any) -> Dict[str, Any]:
        return {"layer_num": args.layer_num}
