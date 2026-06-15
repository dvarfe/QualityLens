#!/usr/bin/env python
"""Generate a presaved KADID-10k dataset with local distortions and masks.

Output layout:
	<output_dir>/
	  images/
		<sample_id>_dist.png
	  masks/
		<sample_id>_mask.png
	  index.csv

The output CSV is compatible with analysis.datasets.LocalKadidPresavedDataset.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.transforms import ToTensor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from training.aug_utils.distortions import (  # noqa: E402
	brighten,
	color_block,
	color_diffusion,
	color_saturation1,
	color_saturation2,
	color_shift,
	darken,
	gaussian_blur,
	high_sharpen,
	impulse_noise,
	jpeg,
	jpeg2000,
	jitter,
	lens_blur,
	linear_contrast_change,
	mean_shift,
	motion_blur,
	multiplicative_noise,
	non_eccentricity_patch,
	pixelate,
	quantization,
	white_noise,
	white_noise_cc,
)


DISTORTION_GROUPS: Dict[str, str] = {
	"gaussian_blur": "blur",
	"lens_blur": "blur",
	"motion_blur": "blur",
	"color_diffusion": "color_distortion",
	"color_shift": "color_distortion",
	"color_quantization": "color_distortion",
	"color_saturation_1": "color_distortion",
	"color_saturation_2": "color_distortion",
	"jpeg2000": "jpeg",
	"jpeg": "jpeg",
	"white_noise": "noise",
	"white_noise_color_component": "noise",
	"impulse_noise": "noise",
	"multiplicative_noise": "noise",
	"denoise": "noise",
	"brighten": "brightness_change",
	"darken": "brightness_change",
	"mean_shift": "brightness_change",
	"jitter": "spatial_distortion",
	"non_eccentricity_patch": "spatial_distortion",
	"pixelate": "spatial_distortion",
	"quantization": "spatial_distortion",
	"color_block": "spatial_distortion",
	"high_sharpen": "sharpness_contrast",
	"contrast_change": "sharpness_contrast",
}


def _color_quantization_rgb(x: torch.Tensor, levels: int) -> torch.Tensor:
	levels = max(int(levels), 2)
	return torch.round(x * (levels - 1)) / float(levels - 1)


def _median_denoise(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
	k = int(kernel_size)
	if k % 2 == 0:
		k += 1
	pad = k // 2

	x4 = x.unsqueeze(0)
	xpad = F.pad(x4, (pad, pad, pad, pad), mode="reflect")
	patches = xpad.unfold(2, k, 1).unfold(3, k, 1)
	h, w = x.shape[1], x.shape[2]
	patches = patches.contiguous().view(1, 3, h, w, k * k)
	denoised = patches.median(dim=-1).values.squeeze(0)
	return denoised


def _contrast_change(x: torch.Tensor, amount: float) -> torch.Tensor:
	return linear_contrast_change(x, amount)


DISTORTIONS: Dict[str, Tuple[Callable[[torch.Tensor, float], torch.Tensor], List[float]]] = {
	"gaussian_blur": (gaussian_blur, [0.1, 0.5, 1.0, 2.0, 5.0]),
	"lens_blur": (lens_blur, [1, 2, 4, 6, 8]),
	"motion_blur": (motion_blur, [1, 2, 4, 6, 10]),
	"color_diffusion": (color_diffusion, [1, 3, 6, 8, 12]),
	"color_shift": (color_shift, [1, 3, 6, 8, 12]),
	"color_quantization": (_color_quantization_rgb, [64, 32, 16, 8, 4]),
	"color_saturation_1": (color_saturation1, [0.4, 0.2, 0.1, 0.0, -0.4]),
	"color_saturation_2": (color_saturation2, [1, 2, 3, 6, 9]),
	"jpeg2000": (jpeg2000, [16, 32, 45, 120, 170]),
	"jpeg": (jpeg, [43, 36, 24, 7, 4]),
	"white_noise": (white_noise, [0.001, 0.002, 0.003, 0.005, 0.01]),
	"white_noise_color_component": (white_noise_cc, [0.0001, 0.0005, 0.001, 0.002, 0.003]),
	"impulse_noise": (impulse_noise, [0.001, 0.005, 0.01, 0.02, 0.03]),
	"multiplicative_noise": (multiplicative_noise, [0.001, 0.005, 0.01, 0.02, 0.05]),
	"denoise": (_median_denoise, [3, 5, 7, 9, 11]),
	"brighten": (brighten, [0.1, 0.2, 0.4, 0.7, 1.1]),
	"darken": (darken, [0.05, 0.1, 0.2, 0.4, 0.8]),
	"mean_shift": (mean_shift, [0.0, 0.08, -0.08, 0.15, -0.15]),
	"jitter": (jitter, [0.05, 0.1, 0.2, 0.5, 1.0]),
	"non_eccentricity_patch": (non_eccentricity_patch, [20, 40, 60, 80, 100]),
	"pixelate": (pixelate, [0.01, 0.05, 0.1, 0.2, 0.5]),
	"quantization": (quantization, [20, 16, 13, 10, 7]),
	"color_block": (color_block, [2, 4, 6, 8, 10]),
	"high_sharpen": (high_sharpen, [1, 2, 3, 6, 12]),
	"contrast_change": (_contrast_change, [0.0, 0.15, -0.4, 0.3, -0.6]),
}


def parse_args() -> argparse.Namespace:
	default_kadid_root = ""
	try:
		from analysis.config import load_sae_vis_config

		default_kadid_root = str(load_sae_vis_config().KADID_IMAGES_PATH)
	except Exception:
		pass

	parser = argparse.ArgumentParser(description="Presave local-mask KADID-10k dataset")
	parser.add_argument(
		"--kadid-root",
		type=str,
		default=default_kadid_root,
		help="KADID root path with images/ subfolder",
	)
	parser.add_argument(
		"--output-dir",
		type=str,
		required=True,
		help="Output directory for images/, masks/, index.csv",
	)
	parser.add_argument(
		"--samples-per-reference",
		type=int,
		default=25,
		help="Number of local samples per reference image",
	)
	parser.add_argument(
		"--mask-coverage-min",
		type=float,
		default=10.0,
		help="Min mask coverage in percent",
	)
	parser.add_argument(
		"--mask-coverage-max",
		type=float,
		default=20.0,
		help="Max mask coverage in percent",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=42,
		help="Random seed",
	)
	parser.add_argument(
		"--max-reference-images",
		type=int,
		default=None,
		help="Optional debug cap for number of reference images",
	)
	parser.add_argument(
		"--overwrite",
		action="store_true",
		help="Overwrite existing index.csv if present",
	)
	return parser.parse_args()


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)


def find_reference_images(kadid_root: Path) -> List[Path]:
	images_dir = kadid_root / "images"
	if not images_dir.exists():
		raise FileNotFoundError(f"images directory not found: {images_dir}")

	dmos_path = kadid_root / "dmos.csv"
	refs: List[Path] = []

	if dmos_path.exists():
		df = pd.read_csv(dmos_path, usecols=["dist_img"])
		ref_names = sorted({str(name).split("_")[0] + ".png" for name in df["dist_img"].dropna()})
		refs = [images_dir / name for name in ref_names if (images_dir / name).is_file()]
	else:
		raise FileNotFoundError(f"dmos.csv not found in {kadid_root}. Cannot determine reference images.")

	refs = sorted(refs, key=lambda p: p.name)
	if not refs:
		raise RuntimeError(f"No reference images found in {images_dir}")
	return refs


def _sample_rectangle_dims(h: int, w: int, target_area: float) -> Tuple[int, int]:
	aspect = random.uniform(0.5, 2.0)
	rect_w = int(round(math.sqrt(target_area * aspect)))
	rect_h = int(round(math.sqrt(target_area / aspect)))
	rect_w = max(1, min(rect_w, w))
	rect_h = max(1, min(rect_h, h))
	return rect_h, rect_w


def _sample_ellipse_dims(h: int, w: int, target_area: float) -> Tuple[int, int]:
	aspect = random.uniform(0.5, 2.0)
	a = math.sqrt((target_area * aspect) / math.pi)
	b = math.sqrt((target_area / aspect) / math.pi)
	ell_w = int(round(2.0 * a))
	ell_h = int(round(2.0 * b))
	ell_w = max(2, min(ell_w, w))
	ell_h = max(2, min(ell_h, h))
	return ell_h, ell_w


def generate_mask(h: int, w: int, min_cov: float, max_cov: float) -> Tuple[np.ndarray, str, float]:
	target_min = min_cov / 100.0
	target_max = max_cov / 100.0

	best_mask = None
	best_shape = "rectangle"
	best_cov = 0.0
	best_gap = float("inf")

	for _ in range(40):
		shape = random.choice(["rectangle", "ellipse"])
		target_cov = random.uniform(target_min, target_max)
		target_area = target_cov * h * w

		if shape == "rectangle":
			mask_h, mask_w = _sample_rectangle_dims(h, w, target_area)
		else:
			mask_h, mask_w = _sample_ellipse_dims(h, w, target_area)

		x0 = random.randint(0, max(0, w - mask_w))
		y0 = random.randint(0, max(0, h - mask_h))
		x1 = x0 + mask_w - 1
		y1 = y0 + mask_h - 1

		mask_img = Image.new("L", (w, h), color=0)
		drawer = ImageDraw.Draw(mask_img)
		if shape == "rectangle":
			drawer.rectangle([x0, y0, x1, y1], fill=255)
		else:
			drawer.ellipse([x0, y0, x1, y1], fill=255)

		mask = np.asarray(mask_img, dtype=np.uint8)
		coverage = float(mask.mean() / 255.0 * 100.0)

		if min_cov <= coverage <= max_cov:
			return mask, shape, coverage

		center_target = (min_cov + max_cov) / 2.0
		gap = abs(coverage - center_target)
		if gap < best_gap:
			best_gap = gap
			best_mask = mask
			best_shape = shape
			best_cov = coverage

	if best_mask is None:
		raise RuntimeError("Failed to generate a mask")
	return best_mask, best_shape, best_cov


def apply_local_distortion(
	img: torch.Tensor,
	mask_u8: np.ndarray,
	dist_name: str,
	dist_level: int,
) -> torch.Tensor:
	fn, values = DISTORTIONS[dist_name]
	level_idx = int(dist_level) - 1
	if level_idx < 0 or level_idx >= len(values):
		raise ValueError(f"Invalid distortion level {dist_level} for {dist_name}")

	value = values[level_idx]
	distorted = fn(img.clone(), value)
	if isinstance(distorted, np.ndarray):
		distorted = torch.as_tensor(distorted, dtype=torch.float32)

	if distorted.dtype != torch.float32:
		distorted = distorted.to(torch.float32)

	mask = torch.from_numpy(mask_u8).to(torch.float32).unsqueeze(0) / 255.0
	mixed = img * (1.0 - mask) + distorted * mask
	mixed = torch.clamp(mixed, 0.0, 1.0)
	return mixed


def tensor_to_pil_rgb(x: torch.Tensor) -> Image.Image:
	y = torch.clamp(x, 0.0, 1.0)
	y = (y.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
	return Image.fromarray(y, mode="RGB")


def main() -> None:
	args = parse_args()
	set_seed(args.seed)

	if not args.kadid_root:
		raise ValueError(
			"KADID root is not set. Provide --kadid-root explicitly."
		)

	kadid_root = Path(args.kadid_root)
	output_dir = Path(args.output_dir)
	out_images = output_dir / "images"
	out_masks = output_dir / "masks"
	out_index = output_dir / "index.csv"

	if out_index.exists() and not args.overwrite:
		raise FileExistsError(
			f"{out_index} already exists. Use --overwrite to regenerate output."
		)

	if args.mask_coverage_min <= 0 or args.mask_coverage_max >= 100:
		raise ValueError("Mask coverage should be inside (0, 100)")
	if args.mask_coverage_min > args.mask_coverage_max:
		raise ValueError("mask-coverage-min should be <= mask-coverage-max")
	if args.samples_per_reference <= 0:
		raise ValueError("samples-per-reference should be > 0")

	refs = find_reference_images(kadid_root)
	if args.max_reference_images is not None:
		refs = refs[: args.max_reference_images]

	output_dir.mkdir(parents=True, exist_ok=True)
	out_images.mkdir(parents=True, exist_ok=True)
	out_masks.mkdir(parents=True, exist_ok=True)

	to_tensor = ToTensor()
	distortion_names = sorted(DISTORTIONS.keys())
	records: List[dict] = []

	total = len(refs) * args.samples_per_reference
	print("=" * 72)
	print("Generating local KADID dataset")
	print(f"  KADID root           : {kadid_root}")
	print(f"  Output dir           : {output_dir}")
	print(f"  Reference images     : {len(refs)}")
	print(f"  Samples per reference: {args.samples_per_reference}")
	print(
		"  Mask coverage range  : "
		f"{args.mask_coverage_min:.2f}-{args.mask_coverage_max:.2f}%"
	)
	print(f"  Total samples        : {total}")
	print(f"  Seed                 : {args.seed}")
	print("=" * 72)

	sample_counter = 0
	for ref_path in refs:
		ref_name = ref_path.stem
		Image.open(ref_path).convert("RGB").save(out_images / ref_path.name)

		image = Image.open(ref_path).convert("RGB")
		img_tensor = to_tensor(image).to(torch.float32)
		_, h, w = img_tensor.shape

		for local_idx in range(args.samples_per_reference):
			dist_name = random.choice(distortion_names)
			dist_level = random.randint(1, 5)

			mask_u8, mask_shape, coverage = generate_mask(
				h,
				w,
				min_cov=args.mask_coverage_min,
				max_cov=args.mask_coverage_max,
			)

			mixed = apply_local_distortion(
				img=img_tensor,
				mask_u8=mask_u8,
				dist_name=dist_name,
				dist_level=dist_level,
			)

			sample_id = f"{ref_name}_{local_idx + 1:03d}"
			dist_file = f"{sample_id}_dist.png"
			mask_file = f"{sample_id}_mask.png"

			tensor_to_pil_rgb(mixed).save(out_images / dist_file)
			Image.fromarray(mask_u8, mode="L").save(out_masks / mask_file)

			records.append(
				{
					"sample_id": sample_id,
					"original_img_path": str((Path("images") / ref_path.name).as_posix()),
					"distorted_img_path": str((Path("images") / dist_file).as_posix()),
					"mask_path": str((Path("masks") / mask_file).as_posix()),
					"dist_type": dist_name,
					"dist_group": DISTORTION_GROUPS[dist_name],
					"dist_level": dist_level,
					"mos": np.nan,
					"local_dist_type": dist_name,
					"local_dist_level": dist_level,
					"mask_shape": mask_shape,
					"mask_coverage": coverage,
				}
			)

			sample_counter += 1
			if sample_counter % 100 == 0 or sample_counter == total:
				print(f"  progress: {sample_counter}/{total}")

	df = pd.DataFrame.from_records(records)
	df.to_csv(out_index, index=False)

	print("Done.")
	print(f"  index: {out_index}")
	print(f"  images: {out_images}")
	print(f"  masks: {out_masks}")


if __name__ == "__main__":
	main()
