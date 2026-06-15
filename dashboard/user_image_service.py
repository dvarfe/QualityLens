from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import io
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from PIL import Image
from torchvision import transforms

from analysis.features.feature_indexing import FeatureMatrix, active_global_feature_ids
from analysis.models import load_iqa_model, load_sae, read_sae_config, sae_encode_acts
import analysis.models as _analysis_models
from analysis.viz.vis_heatmaps import visualize_feature_heatmaps_from_images
from analysis.viz.vis_heatmaps_plotly import empty_heatmap_figure
from dashboard.model_catalog import get_model_record, require_model_record


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
MAX_UPLOAD_IMAGE_SIZE = 512
LIQE_DASHBOARD_CROP_SIZE = 224


def _is_liqe(*, metric: str | None = None, iqa_metric: str | None = None) -> bool:
    if metric is not None and str(metric).strip().upper() == "LIQE":
        return True
    if iqa_metric is not None and str(iqa_metric).strip().lower() in {"liqe", "liqe_mix"}:
        return True
    return False


def _dashboard_crop_size(
    *,
    metric: str,
    iqa_metric: str,
    dataset: str,
) -> int:
    """Match notebooks/08_iou_selector.py and build_activation_cache crop rules."""
    if _is_liqe(metric=metric, iqa_metric=iqa_metric):
        return LIQE_DASHBOARD_CROP_SIZE
    if str(dataset).strip() == "local_kadid":
        return 224
    if str(iqa_metric).strip().lower() == "qalign":
        return 448
    return 512


def _dashboard_downscale_factor(*, hyperparams: dict) -> int:
    """Cache / notebook pipeline does not downscale; use training hyperparams when set."""
    value = hyperparams.get("downscale_factor")
    if value is None:
        return 1
    try:
        return max(1, int(value))
    except Exception:
        return 1


def _image_preprocess(crop_size: int, *, downscale_factor: int = 1) -> transforms.Compose:
    steps: list = []
    factor = int(downscale_factor)
    if factor > 1:
        steps.append(
            transforms.Lambda(
                lambda img, f=factor: img.resize(
                    (max(1, img.size[0] // f), max(1, img.size[1] // f)),
                    Image.LANCZOS,
                )
            )
        )
    steps.extend(
        [
            transforms.CenterCrop(int(crop_size)),
            transforms.ToTensor(),
        ]
    )
    return transforms.Compose(steps)


@dataclass(frozen=True)
class FeatureMapRequest:
    metric: str
    dataset: str
    model_key: str
    feature_id: int
    baseline_image_path: str | None = None
    upload_contents: str | None = None
    upload_filename: str | None = None



def _assets_url(path: Path) -> str:
    rel = path.relative_to(ASSETS_DIR)
    return f"/assets/{rel.as_posix()}"


def _overlay_figure_json(artifacts: list[dict[str, object]]) -> dict | None:
    for item in artifacts:
        if item.get("kind") != "overlay":
            continue
        figure = item.get("figure")
        if isinstance(figure, dict):
            return figure
    return None


def _safe_ext(filename: str | None) -> str:
    if not filename:
        return ".png"
    ext = Path(filename).suffix.lower()
    if ext in {".png", ".jpg", ".jpeg"}:
        return ext
    return ".png"


def _decode_upload(contents: str) -> bytes:
    # dcc.Upload sends "data:<mime>;base64,<payload>"
    if "," not in contents:
        raise ValueError("Upload contents are not base64-encoded.")
    _prefix, b64 = contents.split(",", 1)
    return base64.b64decode(b64)


def _limit_upload_image_size(image: Image.Image, max_size: int = MAX_UPLOAD_IMAGE_SIZE) -> Image.Image:
    image = image.convert("RGB")
    if image.width <= max_size or image.height <= max_size:
        return image

    return transforms.CenterCrop((max_size, max_size))(image)


def _examples_dir(model_key: str) -> Path:
    return ASSETS_DIR / "examples" / str(model_key)


def _acts_path_for_example(image_path: Path) -> Path:
    return image_path.with_suffix(".npz")


def _baseline_meta_path(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}.json")


def _read_baseline_default_feature_id(image_path: Path) -> int | None:
    meta_path = _baseline_meta_path(image_path)
    if not meta_path.exists():
        return None
    try:
        import json

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("default_feature_id", "feature_id"):
        if key in payload:
            try:
                return int(payload[key])
            except Exception:
                return None
    return None


def _asset_url_for_path(path: Path) -> str:
    rel = path.relative_to(ASSETS_DIR)
    return f"/assets/{rel.as_posix()}"


def list_baseline_example_records(model_key: str) -> list[dict[str, object]]:
    """Return baseline examples with optional per-image default feature id.
    Each image may have a sidecar JSON named `<image>.json` (one
    dot before the extension). The sidecar should contain `default_feature_id`
    (or `feature_id`).
    """
    paths = list_baseline_examples(model_key=model_key)
    records: list[dict[str, object]] = []
    for p in paths:
        img_path = Path(p)
        default_fid = _read_baseline_default_feature_id(img_path)
        url = _asset_url_for_path(img_path) if str(img_path).startswith(str(ASSETS_DIR)) else str(img_path)
        records.append(
            {
                "path": str(img_path),
                "url": str(url),
                "label": img_path.name,
                "default_feature_id": default_fid,
            }
        )
    return records


def _write_feature_matrix_npz(
    path: Path,
    *,
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    crop_size: int,
    downscale_factor: int = 1,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    codes = features.codes.tocsr()
    np.savez_compressed(
        path,
        codes_data=codes.data.astype(np.float32, copy=False),
        codes_indices=codes.indices.astype(np.int32, copy=False),
        codes_indptr=codes.indptr.astype(np.int32, copy=False),
        codes_shape=np.asarray(codes.shape, dtype=np.int64),
        column_feature_ids=np.asarray(features.column_feature_ids, dtype=np.int32),
        image_idx=meta_df["image_idx"].to_numpy(dtype=np.int32, copy=False),
        patch_idx=meta_df["patch_idx"].to_numpy(dtype=np.int32, copy=False),
        crop_size=np.asarray([int(crop_size)], dtype=np.int32),
        downscale_factor=np.asarray([int(downscale_factor)], dtype=np.int32),
    )


def _load_feature_matrix_npz(path: Path) -> tuple[pd.DataFrame, FeatureMatrix, int, int]:
    payload = np.load(path, allow_pickle=False)
    shape = tuple(int(v) for v in payload["codes_shape"].tolist())
    codes = sp.csr_matrix(
        (
            payload["codes_data"],
            payload["codes_indices"],
            payload["codes_indptr"],
        ),
        shape=shape,
    )
    column_feature_ids = tuple(int(v) for v in payload["column_feature_ids"].tolist())
    features = FeatureMatrix(codes=codes, column_feature_ids=column_feature_ids)
    meta_df = pd.DataFrame(
        {
            "image_idx": payload["image_idx"].astype(np.int32, copy=False),
            "patch_idx": payload["patch_idx"].astype(np.int32, copy=False),
        }
    )
    crop_size = int(payload["crop_size"][0]) if "crop_size" in payload else 224
    downscale_factor = int(payload["downscale_factor"][0]) if "downscale_factor" in payload else 1
    return meta_df, features, crop_size, downscale_factor


def list_baseline_examples(model_key: str) -> list[str]:
    base = _examples_dir(model_key)
    # Always create the folder on Page 2 entry so users can drop images
    # without running any extra setup scripts.
    base.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        out.append(str(path))
    return out


@lru_cache(maxsize=16)
def _load_models(metric: str, model_key: str, dataset: str, device: str):
    record = require_model_record(metric, model_key)
    checkpoint_path = Path(record.checkpoint_path)
    sae_cfg = read_sae_config(str(checkpoint_path))

    layer_num = int(sae_cfg.get("layer_num", 3))
    iqa_metric = str(sae_cfg.get("iqa_metric", "arniqa-kadid"))
    swin_num = int(sae_cfg.get("swin_num", 2))
    scaling_factor = float(sae_cfg.get("scaling_factor", 1.0))

    dtype = torch.float16 if iqa_metric.lower() == "qalign" else torch.float32
    iqa, layer_name = load_iqa_model(
        layer_num=layer_num,
        device=device,
        iqa_metric=iqa_metric,
        swin_num=swin_num,
    )
    sae = load_sae(
        checkpoint_path=str(checkpoint_path),
        device=device,
        dtype=dtype,
        sae_config=sae_cfg,
    )

    crop_size = int(sae_cfg.get("crop_size", record.hyperparams.get("crop_size", 224)))
    dashboard_crop_size = _dashboard_crop_size(
        metric=metric,
        iqa_metric=iqa_metric,
        dataset=dataset,
    )
    downscale_factor = _dashboard_downscale_factor(hyperparams=record.hyperparams)
    return {
        "iqa": iqa,
        "layer_name": layer_name,
        "sae": sae,
        "scaling_factor": scaling_factor,
        "crop_size": crop_size,
        "dashboard_crop_size": dashboard_crop_size,
        "downscale_factor": downscale_factor,
        "iqa_metric": iqa_metric,
        "checkpoint_path": str(checkpoint_path),
    }


def _ensure_rgb_png(path: Path) -> Path:
    # Normalize to RGB PNG so downstream tooling behaves consistently.
    try:
        img = Image.open(path).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Failed to open image: {exc}") from exc

    if path.suffix.lower() == ".png":
        return path

    out = path.with_suffix(".png")
    img.save(out)
    if out.resolve() != path.resolve():
        path.unlink(missing_ok=True)
    return out


def _load_image_tensor(
    image_path: Path,
    crop_size: int,
    device: str,
    *,
    downscale_factor: int = 1,
) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    t = _image_preprocess(crop_size, downscale_factor=downscale_factor)(img).unsqueeze(0)  # (1, 3, H, W)
    return t.to(device=device)


def _codes_for_single_image(
    *,
    metric: str,
    model_key: str,
    dataset: str,
    image_path: Path,
) -> tuple[pd.DataFrame, FeatureMatrix, int]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = _load_models(metric, model_key, dataset, device)

    iqa = models["iqa"]
    layer_name = str(models["layer_name"])
    sae = models["sae"]
    scaling_factor = float(models["scaling_factor"])
    crop_size = int(models["dashboard_crop_size"])
    downscale_factor = int(models["downscale_factor"])

    img_t = _load_image_tensor(
        image_path,
        crop_size=crop_size,
        device=device,
        downscale_factor=downscale_factor,
    )

    with torch.no_grad():
        _ = iqa(img_t)
        if layer_name not in _analysis_models._iqa_activations:
            raise RuntimeError(f"Missing hooked activations for layer {layer_name!r}")
        acts = _analysis_models._iqa_activations[layer_name].to(device)
        acts = acts * scaling_factor
        codes, _steps = sae_encode_acts(sae, acts)

    codes_np = codes.detach().float().cpu().numpy()  # (P, inner_dim)
    if codes_np.ndim != 2:
        raise ValueError(f"Expected 2D codes (patches, features), got {codes_np.shape}")

    patch_grid = _analysis_models._iqa_activation_grids.get(layer_name)
    patches_per_image = int(codes_np.shape[0])
    if patch_grid is not None:
        grid_h, grid_w = (int(patch_grid[0]), int(patch_grid[1]))
        if grid_h * grid_w != patches_per_image:
            patch_grid = None

    meta_df = pd.DataFrame(
        {
            "image_idx": np.zeros(patches_per_image, dtype=np.int32),
            "patch_idx": np.arange(patches_per_image, dtype=np.int32),
        }
    )
    codes_csr = sp.csr_matrix(codes_np.astype(np.float32, copy=False))
    features = FeatureMatrix.from_codes(codes_csr)
    return meta_df, features, crop_size


def _resolve_overlay_activations(
    request: FeatureMapRequest,
    *,
    image_path: Path | None,
    upload_image: Image.Image | None,
) -> tuple[pd.DataFrame, FeatureMatrix, int, int]:
    metric = str(request.metric).strip().upper()
    model_key = str(request.model_key).strip()
    dataset = str(request.dataset).strip()

    meta_df: pd.DataFrame | None = None
    features: FeatureMatrix | None = None
    crop_size: int | None = None
    downscale_factor: int | None = None

    models_for_crop: dict | None = None
    if request.baseline_image_path and image_path is not None and str(image_path).startswith(str(ASSETS_DIR)):
        acts_path = _acts_path_for_example(image_path)
        if acts_path.exists():
            cached_meta, cached_features, cached_crop, cached_downscale = _load_feature_matrix_npz(acts_path)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            models_for_crop = _load_models(metric, model_key, dataset, device)
            expected_crop = int(models_for_crop["dashboard_crop_size"])
            expected_downscale = int(models_for_crop["downscale_factor"])
            if int(cached_crop) == expected_crop and int(cached_downscale) == expected_downscale:
                meta_df, features, crop_size, downscale_factor = (
                    cached_meta,
                    cached_features,
                    cached_crop,
                    cached_downscale,
                )

    if meta_df is None or features is None or crop_size is None or downscale_factor is None:
        if upload_image is not None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            models = models_for_crop or _load_models(metric, model_key, dataset, device)
            iqa = models["iqa"]
            layer_name = str(models["layer_name"])
            sae = models["sae"]
            scaling_factor = float(models["scaling_factor"])
            crop_size = int(models["dashboard_crop_size"])
            downscale_factor = int(models["downscale_factor"])

            img_t = _image_preprocess(crop_size, downscale_factor=downscale_factor)(upload_image).unsqueeze(0).to(
                device=device
            )

            with torch.no_grad():
                _ = iqa(img_t)
                if layer_name not in _analysis_models._iqa_activations:
                    raise RuntimeError(f"Missing hooked activations for layer {layer_name!r}")
                acts = _analysis_models._iqa_activations[layer_name].to(device)
                acts = acts * scaling_factor
                codes, _steps = sae_encode_acts(sae, acts)

            codes_np = codes.detach().float().cpu().numpy()
            patches_per_image = int(codes_np.shape[0])
            meta_df = pd.DataFrame(
                {
                    "image_idx": np.zeros(patches_per_image, dtype=np.int32),
                    "patch_idx": np.arange(patches_per_image, dtype=np.int32),
                }
            )
            features = FeatureMatrix.from_codes(sp.csr_matrix(codes_np.astype(np.float32, copy=False)))
        else:
            assert image_path is not None
            meta_df, features, crop_size = _codes_for_single_image(
                metric=metric,
                model_key=model_key,
                dataset=dataset,
                image_path=image_path,
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            models = models_for_crop or _load_models(metric, model_key, dataset, device)
            downscale_factor = int(models["downscale_factor"])
        if request.baseline_image_path and image_path is not None and str(image_path).startswith(str(ASSETS_DIR)):
            try:
                acts_path = _acts_path_for_example(image_path)
                if not acts_path.exists():
                    _write_feature_matrix_npz(
                        acts_path,
                        meta_df=meta_df,
                        features=features,
                        crop_size=int(crop_size),
                        downscale_factor=int(downscale_factor),
                    )
            except Exception:
                pass

    assert meta_df is not None and features is not None and crop_size is not None and downscale_factor is not None
    return meta_df, features, int(crop_size), int(downscale_factor)


def _resolve_feature_map_image(
    request: FeatureMapRequest,
) -> tuple[Path | None, Image.Image | None]:
    """Resolve baseline path or decoded upload image from a feature-map request."""
    image_path: Path | None = None
    upload_image: Image.Image | None = None

    if request.upload_contents:
        raw = _decode_upload(request.upload_contents)
        upload_image = _limit_upload_image_size(Image.open(io.BytesIO(raw)))
    elif request.baseline_image_path:
        image_path = Path(request.baseline_image_path)
        if not image_path.is_absolute():
            image_path = (PROJECT_ROOT / image_path).resolve()
        image_path = _ensure_rgb_png(image_path)
    else:
        raise ValueError("Either upload_contents or baseline_image_path must be provided.")

    return image_path, upload_image


def active_feature_ids_for_request(request: FeatureMapRequest) -> frozenset[int]:
    """Global SAE feature ids with non-zero activations on the request image."""
    image_path, upload_image = _resolve_feature_map_image(request)
    _meta_df, features, _crop_size, _downscale_factor = _resolve_overlay_activations(
        request,
        image_path=image_path,
        upload_image=upload_image,
    )
    return active_global_feature_ids(features)


def render_feature_overlay_figure(request: FeatureMapRequest) -> dict:
    """Render a single-feature heatmap overlay; returns Plotly figure JSON (no disk I/O)."""
    feature_id = int(request.feature_id)

    upload_name = "upload.png"
    if request.upload_contents:
        image_path, upload_image = _resolve_feature_map_image(request)
        upload_name = request.upload_filename or upload_name
    elif request.baseline_image_path:
        image_path, upload_image = _resolve_feature_map_image(request)
    else:
        raise ValueError("Either upload_contents or baseline_image_path must be provided.")

    meta_df, features, crop_size, downscale_factor = _resolve_overlay_activations(
        request,
        image_path=image_path,
        upload_image=upload_image,
    )
    preprocess = _image_preprocess(crop_size, downscale_factor=downscale_factor)

    viz_kw = dict(
        meta=meta_df,
        features=features,
        image_indices=[0],
        feature_ids=[feature_id],
        patches_per_image=None,
        crop_size=crop_size,
        img_size_inches=4.5,
        show_mask=False,
        save_dir=None,
        show_img=False,
        backend="plotly",
        plotly_layout="compact",
    )

    if upload_image is not None:
        artifacts = visualize_feature_heatmaps_from_images(
            images=[upload_image],
            image_names=[str(upload_name)],
            preprocess=preprocess,
            **viz_kw,
        )
    else:
        baseline_image = Image.open(image_path).convert("RGB")
        artifacts = visualize_feature_heatmaps_from_images(
            images=[baseline_image],
            image_names=[str(image_path)],
            preprocess=preprocess,
            **viz_kw,
        )

    figure = _overlay_figure_json(artifacts)
    if figure is None:
        return empty_heatmap_figure("Overlay unavailable.").to_plotly_json()
    return figure


def render_feature_overlay(request: FeatureMapRequest) -> dict:
    return render_feature_overlay_figure(request)
