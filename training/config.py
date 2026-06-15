"""CLI argument parsing for SAE training."""

from __future__ import annotations

import argparse
import os
from typing import Optional

from training.iqa_backends.registry import get_iqa_backend


def build_arg_parser(default_iqa_model: Optional[str] = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Sparse Autoencoder on IQA activations.")

    parser.add_argument(
        "--iqa-model",
        type=str,
        default=default_iqa_model or "arniqa-kadid",
        choices=[
            "arniqa-kadid",
            "maniqa",
            "liqe",
            "liqe_mix",
            "topiq_nr",
            "qalign",
        ],
        help="IQA model to extract activations from.",
    )
    parser.add_argument("--experiment-num", type=str, default="0", help="Experiment number.")
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token.")
    parser.add_argument("--learning-rate", type=float, default=1.2e-4, help="Learning rate.")
    parser.add_argument(
        "--lambda-param",
        type=float,
        default=5e-6,
        help="Lambda parameter in loss (sparsity penalty).",
    )
    parser.add_argument(
        "--inner-dim",
        type=int,
        default=10000,
        help="SAE inner dimension. Ignored if --expansion-factor is set.",
    )
    parser.add_argument(
        "--expansion-factor",
        type=int,
        default=None,
        help="If set, inner_dim = sae_input_dim * expansion_factor.",
    )
    parser.add_argument(
        "--weight-norm-init",
        type=float,
        default=0.3,
        help="Initial decoder column norm for standard SAE.",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.8,
        help="Fraction of dataset used for training.",
    )
    parser.add_argument("--n-epochs", type=int, default=20, help="Number of epochs.")
    parser.add_argument("--downscale-factor", type=int, default=None, help="Image downscale factor.")
    parser.add_argument("--crop-size", type=int, default=None, help="Crop size for training images.")
    parser.add_argument("--grad-clip-val", type=float, default=1, help="Gradient clipping value.")
    parser.add_argument("--weight-decay", type=float, default=0, help="Weight decay.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size per device.")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument(
        "--save-steps",
        type=int,
        default=4990,
        help="Save checkpoint every N optimizer steps.",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help="Mixed precision mode.",
    )
    parser.add_argument("--local-rank", type=int, default=-1, help="Distributed local rank.")
    parser.add_argument(
        "--iqa-model-weight-type",
        type=str,
        default=None,
        help="Weight dtype for IQA model inference (fp32/fp16/bf16).",
    )
    parser.add_argument("--output-dir", type=str, default="out", help="Output directory.")
    parser.add_argument(
        "--non-dist-prob",
        type=str,
        default=None,
        help="1 - probability of image degradation.",
    )
    parser.add_argument("--logging-dir", type=str, default="logs", help="TensorBoard log directory.")
    parser.add_argument(
        "--scaling-factor",
        type=float,
        default=9.5,
        help="Activation scaling factor.",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=0.25,
        help="Fraction of spatial positions sampled per batch.",
    )
    parser.add_argument(
        "--use-lambda-scaling",
        type=int,
        default=0,
        help="Linearly increase lambda during training (1=yes).",
    )
    parser.add_argument("--job-name", type=str, default=None, help="Tracker job name.")
    parser.add_argument(
        "--use-tqdm",
        action="store_true",
        help="Enable tqdm progress bars.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--aux-alpha",
        type=float,
        default=0.0,
        help="Auxiliary loss weight (placeholder).",
    )
    parser.add_argument(
        "--sae-type",
        type=str,
        default="sae",
        choices=["sae", "mp_sae"],
        help="SAE architecture type.",
    )
    parser.add_argument(
        "--mp-threshold",
        type=float,
        default=0.1,
        help="MP-SAE residual threshold.",
    )
    parser.add_argument(
        "--mp-normalize",
        type=int,
        default=1,
        help="Unit-norm MP-SAE atoms (1=yes).",
    )
    parser.add_argument(
        "--scheduler-type",
        type=str,
        default="step",
        choices=["step", "wsd"],
        help="LR scheduler type.",
    )
    parser.add_argument("--wsd-warmup-steps", type=int, default=100)
    parser.add_argument("--wsd-cooldown-frac", type=float, default=0.2)
    parser.add_argument("--wsd-end-lr-factor", type=float, default=0.1)
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Override default HuggingFace dataset for the IQA backend.",
    )

    return parser


def parse_args(default_iqa_model: Optional[str] = None):
    import sys

    if default_iqa_model:
        iqa_model = default_iqa_model
    else:
        pre_parser = argparse.ArgumentParser(add_help=False)
        pre_parser.add_argument(
            "--iqa-model",
            type=str,
            default="arniqa-kadid",
            choices=[
                "arniqa-kadid",
                "maniqa",
                "liqe",
                "liqe_mix",
                "topiq_nr",
                "qalign",
            ],
        )
        pre_args, _ = pre_parser.parse_known_args(sys.argv[1:])
        iqa_model = pre_args.iqa_model

    parser = build_arg_parser(default_iqa_model=iqa_model)
    backend = get_iqa_backend(iqa_model)
    backend.add_layer_args(parser)

    args = parser.parse_args()
    if default_iqa_model:
        args.iqa_model = default_iqa_model

    backend = get_iqa_backend(args.iqa_model)
    backend.apply_backend_defaults(args)

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args, backend
