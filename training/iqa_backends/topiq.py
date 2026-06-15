from typing import Any, Dict

import torch
import pyiqa  # type: ignore

from training.constants import BENJ_DATASET
from training.iqa_backends.base import BaseIqaBackend, HookContext
from training.iqa_backends.registry import register_iqa_backend


@register_iqa_backend("topiq_nr")
class TopiqBackend(BaseIqaBackend):
    metric_name = "topiq_nr"
    default_dataset = BENJ_DATASET
    default_downscale_factor = 2

    def add_layer_args(self, parser) -> None:
        parser.add_argument(
            "--score-linear-idx",
            type=int,
            default=4,
            help="Index in model.net.score_linear to extract activations from.",
        )

    def create_model(self, device, dtype: torch.dtype, args: Any = None):
        model = pyiqa.create_metric(
            self.metric_name, as_loss=False, device=device, loss_reduction="none"
        )
        model.to(device, dtype=dtype)
        return model

    def infer_input_dim(self, model, device, dtype: torch.dtype, args: Any) -> int:
        mock_tensor = self._mock_input(device, dtype, args.crop_size)
        layer_shape = [mock_tensor.shape]

        def hook_fn(_module, _inp, out):
            out_shape = out.shape
            if len(out_shape) == 1:
                out_shape = (1, out_shape[0])
            layer_shape[0] = out_shape

        handle = model.net.score_linear[args.score_linear_idx].register_forward_hook(hook_fn)
        with torch.no_grad():
            model(mock_tensor)
        handle.remove()
        shape = layer_shape[0]
        return shape[1] if len(shape) == 2 else shape[0]

    def register_hook(self, model, args: Any) -> HookContext:
        layer_name = f"topiq_score_linear_{args.score_linear_idx}"
        activations: dict = {}

        def get_activation(name):
            def hook(_module, _inp, out):
                out_detached = out.detach()
                activations[name] = out_detached.reshape(-1, out_detached.shape[-1])

            return hook

        handle = model.net.score_linear[args.score_linear_idx].register_forward_hook(
            get_activation(layer_name)
        )
        return HookContext(handle=handle, activations=activations, layer_name=layer_name)

    def sae_config_fields(self, args: Any, sae_input_dim: int, inner_dim: int) -> Dict[str, Any]:
        return {
            "iqa_metric": self.metric_name,
            "score_linear_idx": args.score_linear_idx,
            "scaling_factor": args.scaling_factor,
            "sae_type": args.sae_type,
            "sae_input_dim": sae_input_dim,
            "inner_dim": inner_dim,
            "weight_norm_init": args.weight_norm_init,
            "mp_threshold": args.mp_threshold,
            "mp_normalize": bool(args.mp_normalize),
        }

    def hyperparams_fields(self, args: Any) -> Dict[str, Any]:
        return {"score_linear_idx": args.score_linear_idx}
