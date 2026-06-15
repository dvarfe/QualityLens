"""Activation distribution plots for QGround / SRGround SAE features."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.patches import Patch

from analysis.datasets import (
    QGROUND_DISTORTION_TYPES,
    SRGROUND_DISTORTION_TYPES,
    _rgb2label_qground,
    qground_mask_rgb_for_meta_row,
    srground_label_map_for_meta_row,
)
from analysis.features.feature_indexing import FeatureMatrix
from analysis.metrics.iou_utils import _mask_label_for_dist_type


NormalizeOver = Literal['active', 'all']

_BACKGROUND_DIST_GROUP_COLOR = (0.68, 0.68, 0.68)


def normalize_target_dist_type(target_dist_type: str, dataset: str) -> str:
    """Map distortion names between QGround and SRGround conventions."""
    name = str(target_dist_type).strip()
    if dataset == 'SRGround' and name == 'low light':
        return 'lowlight'
    if dataset == 'QGround' and name == 'lowlight':
        return 'low light'
    return name


def _center_crop_array(arr: np.ndarray, crop_size: int) -> np.ndarray:
    height, width = arr.shape[:2]
    crop_h = min(int(crop_size), height)
    crop_w = min(int(crop_size), width)
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    return arr[top : top + crop_h, left : left + crop_w]


def _infer_patch_grid(meta_df: pd.DataFrame) -> Tuple[int, int]:
    if 'patch_idx' in meta_df.columns:
        patches_per_image = int(meta_df['patch_idx'].max()) + 1
    else:
        patches_per_image = int(meta_df.groupby('image_idx').size().mode().iloc[0])
    spatial = int(math.isqrt(patches_per_image))
    if spatial * spatial != patches_per_image:
        raise ValueError(
            f'patches_per_image={patches_per_image} is not a perfect square; '
            'cannot infer patch grid.'
        )
    return spatial, spatial


def _load_cropped_label_map(
    meta_row: pd.Series,
    *,
    dataset: str,
    dataset_root: str | Path,
    crop_size: int,
) -> np.ndarray | None:
    dataset_root = Path(dataset_root)
    if dataset == 'QGround':
        mask_rgb = qground_mask_rgb_for_meta_row(meta_row, dataset_root=dataset_root)
        if mask_rgb is None:
            return None
        label_map = _rgb2label_qground(mask_rgb)
    elif dataset == 'SRGround':
        label_map = srground_label_map_for_meta_row(meta_row, dataset_root=dataset_root)
        if label_map is None:
            return None
    else:
        raise ValueError(f'Unsupported dataset for target patch coverage: {dataset!r}')

    return _center_crop_array(label_map.astype(np.uint8, copy=False), crop_size)


def _pool_target_coverage(
    label_map: np.ndarray,
    target_label: int,
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    binary = (label_map == int(target_label)).astype(np.float32)
    tensor = torch.from_numpy(binary).unsqueeze(0).unsqueeze(0)
    pooled = F.adaptive_avg_pool2d(tensor, (grid_h, grid_w))
    return pooled.reshape(-1).cpu().numpy().astype(np.float32)


def _approximate_target_coverage_from_cache(
    meta_df: pd.DataFrame,
    target_label: int,
) -> np.ndarray:
    labels = meta_df['patch_mask_label'].to_numpy(dtype=np.int16)
    coverage = meta_df['patch_mask_coverage'].to_numpy(dtype=np.float32)
    return np.where(labels == int(target_label), coverage, 0.0).astype(np.float32)


def compute_target_patch_coverage(
    meta_df: pd.DataFrame,
    target_dist_type: str,
    *,
    dataset: str,
    dataset_root: str | Path,
    crop_size: int = 512,
    use_cached_approx: bool = False,
    show_progress: bool = False,
) -> np.ndarray:
    """Per-patch coverage of ``target_dist_type`` in ``[0, 1]``, aligned with ``meta_df`` rows."""
    if 'image_idx' not in meta_df.columns:
        raise ValueError("meta_df must contain 'image_idx'.")

    normalized_target = normalize_target_dist_type(target_dist_type, dataset)
    target_label = _mask_label_for_dist_type(normalized_target)
    if target_label is None or int(target_label) <= 0:
        raise ValueError(f'Unknown target distortion type: {target_dist_type!r}')

    if use_cached_approx:
        required = {'patch_mask_label', 'patch_mask_coverage'}
        if required.issubset(meta_df.columns):
            return _approximate_target_coverage_from_cache(meta_df, int(target_label))

    grid_h, grid_w = _infer_patch_grid(meta_df)
    coverage = np.zeros(len(meta_df), dtype=np.float32)

    groups = meta_df.groupby('image_idx', sort=False)
    iterator = groups
    if show_progress:
        from tqdm.auto import tqdm

        iterator = tqdm(groups, desc='target patch coverage', total=groups.ngroups)

    for image_idx, group_df in iterator:
        group_df = group_df.sort_values('patch_idx') if 'patch_idx' in group_df.columns else group_df
        if len(group_df) != grid_h * grid_w:
            raise ValueError(
                f'Patch row count mismatch for image_idx={image_idx}: '
                f'got {len(group_df)}, expected {grid_h * grid_w}.'
            )

        meta_row = group_df.iloc[0]
        label_map = _load_cropped_label_map(
            meta_row,
            dataset=dataset,
            dataset_root=dataset_root,
            crop_size=crop_size,
        )
        if label_map is None:
            patch_cov = np.zeros(grid_h * grid_w, dtype=np.float32)
        else:
            patch_cov = _pool_target_coverage(label_map, int(target_label), grid_h, grid_w)

        coverage[group_df.index.to_numpy()] = patch_cov

    return coverage


def _feature_activations(features: FeatureMatrix, feature_id: int) -> np.ndarray:
    col = features.column_for(int(feature_id))
    return features.codes[:, col].toarray().ravel().astype(np.float32)


def _reference_activations_for_normalize(
    activations: np.ndarray,
    active_mask: np.ndarray,
    normalize_over: NormalizeOver,
) -> np.ndarray:
    if normalize_over == 'active':
        return activations[active_mask]
    return activations


def _activation_normalize_scale(
    activations: np.ndarray,
    active_mask: np.ndarray,
    *,
    normalize_over: NormalizeOver,
    activation_clip_quantile: Optional[float] = None,
) -> float:
    """Scale for relative activations: max or q-quantile of the reference set."""
    ref = _reference_activations_for_normalize(activations, active_mask, normalize_over)
    if ref.size == 0:
        return 1.0

    if activation_clip_quantile is None:
        scale = float(ref.max())
    else:
        q = float(activation_clip_quantile)
        if not 0.0 < q <= 1.0:
            raise ValueError(f'activation_clip_quantile must be in (0, 1], got {q!r}')
        scale = float(np.quantile(ref, q))

    return max(scale, 1e-12)


def _relative_active_activations(
    activations: np.ndarray,
    active_mask: np.ndarray,
    *,
    normalize_over: NormalizeOver,
    activation_clip_quantile: Optional[float] = None,
) -> tuple[np.ndarray, float]:
    scale = _activation_normalize_scale(
        activations,
        active_mask,
        normalize_over=normalize_over,
        activation_clip_quantile=activation_clip_quantile,
    )
    rel = activations[active_mask] / scale
    if activation_clip_quantile is not None:
        rel = np.minimum(rel, 1.0)
    return rel.astype(np.float32), scale


def _activation_axis_label(activation_clip_quantile: Optional[float]) -> str:
    if activation_clip_quantile is None:
        return 'Activation level (relative to max)'
    q_pct = int(round(float(activation_clip_quantile) * 100))
    return f'Activation level (relative to {q_pct}th percentile, capped at 1)'


def _format_active_activation_xaxis(ax: plt.Axes) -> None:
    """Label the left x tick as >0 (active patches only; no mass at activation=0)."""
    ticks = ax.get_xticks()
    labels: list[str] = []
    replaced = False
    for tick in ticks:
        if not replaced and abs(float(tick)) < 1e-12:
            labels.append('>0')
            replaced = True
        else:
            labels.append(f'{float(tick):g}')
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def prepare_active_patch_data(
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    target_dist_type: str,
    *,
    dataset: str,
    dataset_root: str | Path,
    activation_threshold: float = 0.0,
    normalize_over: NormalizeOver = 'active',
    activation_clip_quantile: Optional[float] = None,
    crop_size: int = 512,
    max_points: Optional[int] = 200_000,
    use_cached_approx: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, object]:
    """Collect normalized activations and specificity for active patches only."""
    activations = _feature_activations(features, feature_id)
    specificity = compute_target_patch_coverage(
        meta_df,
        target_dist_type,
        dataset=dataset,
        dataset_root=dataset_root,
        crop_size=crop_size,
        use_cached_approx=use_cached_approx,
    )

    active_mask = activations > float(activation_threshold)
    n_total = int(len(activations))
    n_active = int(active_mask.sum())
    zero_fraction = 1.0 - (n_active / n_total) if n_total else 1.0

    if n_active == 0:
        return {
            'activation_rel': np.array([], dtype=np.float32),
            'specificity': np.array([], dtype=np.float32),
            'image_idx': np.array([], dtype=np.int64),
            'n_total': n_total,
            'n_active': n_active,
            'zero_fraction': zero_fraction,
            'max_activation': 0.0,
            'norm_scale': 0.0,
        }

    activation_rel, norm_scale = _relative_active_activations(
        activations,
        active_mask,
        normalize_over=normalize_over,
        activation_clip_quantile=activation_clip_quantile,
    )
    spec_active = specificity[active_mask]
    image_idx = meta_df.loc[active_mask, 'image_idx'].to_numpy(dtype=np.int64)

    if max_points is not None and len(activation_rel) > int(max_points):
        rng = rng or np.random.default_rng(0)
        keep = rng.choice(len(activation_rel), size=int(max_points), replace=False)
        activation_rel = activation_rel[keep]
        spec_active = spec_active[keep]
        image_idx = image_idx[keep]

    return {
        'activation_rel': activation_rel,
        'specificity': spec_active,
        'image_idx': image_idx,
        'n_total': n_total,
        'n_active': n_active,
        'zero_fraction': zero_fraction,
        'max_activation': float(norm_scale),
        'norm_scale': float(norm_scale),
    }


def resolve_feature_id_from_iou(
    iou_df: pd.DataFrame,
    target_dist_type: str,
    *,
    dataset: str,
) -> int:
    """Pick the feature with highest IoU for the target distortion row."""
    if iou_df.empty:
        raise ValueError('IoU table is empty.')

    normalized_target = normalize_target_dist_type(target_dist_type, dataset)
    if normalized_target not in iou_df.index:
        candidates = [idx for idx in iou_df.index if str(idx).strip() == normalized_target]
        if not candidates:
            raise KeyError(
                f"Target distortion {target_dist_type!r} not found in IoU table index: "
                f'{list(iou_df.index)}'
            )
        row_key = candidates[0]
    else:
        row_key = normalized_target

    row = iou_df.loc[row_key]
    numeric = pd.to_numeric(row, errors='coerce')
    if numeric.notna().sum() == 0:
        raise ValueError(f'No numeric IoU values for distortion row {row_key!r}.')
    return int(numeric.idxmax())


def _per_image_relative_activations(
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    *,
    normalize_over: NormalizeOver,
    activation_threshold: float,
    activation_clip_quantile: Optional[float] = None,
) -> tuple[dict[int, float], int]:
    """Return max relative activation per active image and total distinct images in meta."""
    activations = _feature_activations(features, feature_id)
    image_idx_arr = meta_df['image_idx'].to_numpy(dtype=np.int64)
    n_images_total = int(np.unique(image_idx_arr).size)

    active_mask = activations > float(activation_threshold)
    if not np.any(active_mask):
        return {}, n_images_total

    scale = _activation_normalize_scale(
        activations,
        active_mask,
        normalize_over=normalize_over,
        activation_clip_quantile=activation_clip_quantile,
    )
    rel = activations / scale
    if activation_clip_quantile is not None:
        rel = np.minimum(rel, 1.0)

    per_image_max: dict[int, float] = {}
    for img_idx in np.unique(image_idx_arr[active_mask]):
        patch_mask = image_idx_arr == img_idx
        per_image_max[int(img_idx)] = float(rel[patch_mask].max())

    return per_image_max, n_images_total


def _count_images_in_activation_range(
    per_image_max: dict[int, float],
    activation_range: Tuple[float, float],
) -> int:
    low, high = activation_range
    return sum(1 for value in per_image_max.values() if low <= value <= high)


def _select_example_image_indices_from_per_image(
    per_image_max: dict[int, float],
    *,
    activation_range: Tuple[float, float],
    n_images: int,
) -> list[int]:
    low, high = activation_range
    in_range = {
        img_idx: value
        for img_idx, value in per_image_max.items()
        if low <= value <= high
    }
    if not in_range:
        return []

    ranked = sorted(in_range.items(), key=lambda item: item[1], reverse=True)
    return [img_idx for img_idx, _ in ranked[: int(n_images)]]


def _print_image_activation_stats(
    feature_id: int,
    per_image_max: dict[int, float],
    n_images_total: int,
    *,
    low_act_range: Tuple[float, float],
    high_act_range: Tuple[float, float],
) -> None:
    n_active = len(per_image_max)
    n_low = _count_images_in_activation_range(per_image_max, low_act_range)
    n_high = _count_images_in_activation_range(per_image_max, high_act_range)
    active_pct = 100.0 * n_active / n_images_total if n_images_total else 0.0
    print(
        f'Feature F#{int(feature_id)}: active on {n_active:,} / {n_images_total:,} '
        f'images ({active_pct:.1f}%)'
    )
    print(
        f'Low activation ({low_act_range[0]:.2f}–{low_act_range[1]:.2f}): {n_low:,} images'
    )
    print(
        f'High activation ({high_act_range[0]:.2f}–{high_act_range[1]:.2f}): {n_high:,} images'
    )


def _select_example_image_indices(
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    *,
    activation_range: Tuple[float, float],
    normalize_over: NormalizeOver,
    activation_threshold: float,
    activation_clip_quantile: Optional[float] = None,
    n_images: int,
) -> list[int]:
    per_image_max, _ = _per_image_relative_activations(
        meta_df,
        features,
        feature_id,
        normalize_over=normalize_over,
        activation_threshold=activation_threshold,
        activation_clip_quantile=activation_clip_quantile,
    )
    return _select_example_image_indices_from_per_image(
        per_image_max,
        activation_range=activation_range,
        n_images=n_images,
    )


def _resolve_image_paths(meta_df: pd.DataFrame, dataset_root: str | Path) -> dict[int, str]:
    dataset_root = Path(dataset_root)
    path_col = next(
        (col for col in ('distorted_img_path', 'image_path', 'img_path') if col in meta_df.columns),
        None,
    )
    if path_col is None:
        return {}

    mapping = (
        meta_df[['image_idx', path_col]]
        .dropna()
        .drop_duplicates(subset=['image_idx'])
        .set_index('image_idx')[path_col]
        .astype(str)
        .to_dict()
    )
    resolved: dict[int, str] = {}
    for image_idx, rel_path in mapping.items():
        path = Path(rel_path)
        if path.is_absolute():
            resolved[int(image_idx)] = str(path)
        else:
            resolved[int(image_idx)] = str(dataset_root / rel_path)
    return resolved


def select_activation_spectrum_examples(
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    *,
    dataset_root: str | Path,
    activation_threshold: float = 0.0,
    normalize_over: NormalizeOver = 'active',
    activation_clip_quantile: Optional[float] = None,
    low_act_range: Tuple[float, float] = (0.05, 0.18),
    high_act_range: Tuple[float, float] = (0.4, 0.95),
    n_images: int = 4,
) -> dict[str, object]:
    """Pick example images from the low/high ends of the relative activation spectrum."""
    per_image_max, n_images_total = _per_image_relative_activations(
        meta_df,
        features,
        feature_id,
        normalize_over=normalize_over,
        activation_threshold=activation_threshold,
        activation_clip_quantile=activation_clip_quantile,
    )
    path_map = _resolve_image_paths(meta_df, dataset_root)
    low_indices = _select_example_image_indices_from_per_image(
        per_image_max,
        activation_range=low_act_range,
        n_images=n_images,
    )
    high_indices = _select_example_image_indices_from_per_image(
        per_image_max,
        activation_range=high_act_range,
        n_images=n_images,
    )

    def _pack(indices: list[int]) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for image_idx in indices:
            if image_idx not in path_map:
                continue
            rows.append(
                {
                    'image_idx': int(image_idx),
                    'path': path_map[image_idx],
                    'max_rel_activation': float(per_image_max[image_idx]),
                }
            )
        return rows

    return {
        'feature_id': int(feature_id),
        'n_images_total': n_images_total,
        'n_active_images': len(per_image_max),
        'low_act_range': low_act_range,
        'high_act_range': high_act_range,
        'low': _pack(low_indices),
        'high': _pack(high_indices),
    }


def save_activation_spectrum_heatmaps(
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    *,
    dataset: str,
    dataset_root: str | Path,
    crop_size: int = 512,
    save_dir: Optional[str | Path] = None,
    save_ext: str = 'svg',
    show_img: bool = False,
    activation_threshold: float = 0.0,
    normalize_over: NormalizeOver = 'active',
    activation_clip_quantile: Optional[float] = None,
    low_act_range: Tuple[float, float] = (0.05, 0.18),
    high_act_range: Tuple[float, float] = (0.4, 0.95),
    n_images: int = 4,
) -> dict[str, object]:
    """Save heatmaps for low/high activation example images for a feature."""
    examples = select_activation_spectrum_examples(
        meta_df,
        features,
        feature_id,
        dataset_root=dataset_root,
        activation_threshold=activation_threshold,
        normalize_over=normalize_over,
        activation_clip_quantile=activation_clip_quantile,
        low_act_range=low_act_range,
        high_act_range=high_act_range,
        n_images=n_images,
    )

    from analysis.viz.vis_heatmaps import visualize_feature_heatmaps

    saved: dict[str, list[dict[str, object]]] = {'low': [], 'high': []}

    for label in ('low', 'high'):
        rows = examples[label]
        if not rows:
            continue
        image_indices = [int(row['image_idx']) for row in rows]
        image_paths = [str(row['path']) for row in rows]
        label_save_dir = None
        if save_dir is not None:
            label_save_dir = str(Path(save_dir) / label)
            Path(label_save_dir).mkdir(parents=True, exist_ok=True)
        saved[label] = visualize_feature_heatmaps(
            meta=meta_df,
            features=features,
            image_indices=image_indices,
            image_paths=image_paths,
            feature_ids=[int(feature_id)],
            crop_size=crop_size,
            show_mask=True,
            save_dir=label_save_dir,
            save_ext=save_ext,
            file_prefix=f'act_dist_{label}_',
            show_img=show_img,
            dataset_root=str(dataset_root),
            dataset=dataset,
        )

    print(
        f'Spectrum examples F#{int(feature_id)}: '
        f'{len(saved["low"])} low, {len(saved["high"])} high heatmaps'
        + (f' -> {save_dir}' if save_dir is not None else '')
    )
    return {**examples, 'saved': saved}


def plot_feature_activation_distribution(
    *,
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    target_dist_type: str,
    dataset: str,
    dataset_root: str | Path,
    activation_threshold: float = 0.0,
    normalize_over: NormalizeOver = 'active',
    activation_clip_quantile: Optional[float] = None,
    n_bins: int = 80,
    n_example_images: int = 4,
    low_act_range: Tuple[float, float] = (0.05, 0.18),
    high_act_range: Tuple[float, float] = (0.4, 0.95),
    crop_size: int = 512,
    max_points_for_plot: Optional[int] = 200_000,
    use_cached_approx: bool = False,
    save_path: Optional[str | Path] = None,
    show: bool = True,
    show_examples: bool = True,
    example_save_dir: Optional[str] = None,
) -> plt.Figure:
    """Plot activation density colored by target-class specificity (Anthropic-style layout)."""
    normalized_target = normalize_target_dist_type(target_dist_type, dataset)
    patch_data = prepare_active_patch_data(
        meta_df,
        features,
        feature_id,
        target_dist_type,
        dataset=dataset,
        dataset_root=dataset_root,
        activation_threshold=activation_threshold,
        normalize_over=normalize_over,
        activation_clip_quantile=activation_clip_quantile,
        crop_size=crop_size,
        max_points=max_points_for_plot,
        use_cached_approx=use_cached_approx,
    )

    activation_rel = np.asarray(patch_data['activation_rel'], dtype=np.float32)
    specificity = np.asarray(patch_data['specificity'], dtype=np.float32)
    zero_fraction = float(patch_data['zero_fraction'])
    n_active = int(patch_data['n_active'])
    n_total = int(patch_data['n_total'])

    fig = plt.figure(figsize=(12, 10))
    height_ratios = [3.0, 1.2, 2.5] if show_examples else [3.0, 1.2]
    gs = gridspec.GridSpec(len(height_ratios), 1, height_ratios=height_ratios, hspace=0.25)
    ax_density = fig.add_subplot(gs[0, 0])
    ax_cond = fig.add_subplot(gs[1, 0], sharex=ax_density)

    title = (
        f'Feature activation distributions for {normalized_target} '
        f'F#{int(feature_id)} ({dataset})'
    )
    fig.suptitle(title, fontsize=14, y=0.98)

    if activation_rel.size == 0:
        ax_density.text(
            0.5,
            0.5,
            'No active patches for this feature.',
            ha='center',
            va='center',
            transform=ax_density.transAxes,
        )
        ax_density.set_xlim(0.0, 1.0)
        ax_density.set_ylabel('Density')
        ax_density.set_xlabel(_activation_axis_label(activation_clip_quantile))
        _, n_images_total = _per_image_relative_activations(
            meta_df,
            features,
            feature_id,
            normalize_over=normalize_over,
            activation_threshold=activation_threshold,
            activation_clip_quantile=activation_clip_quantile,
        )
        _print_image_activation_stats(
            feature_id,
            {},
            n_images_total,
            low_act_range=low_act_range,
            high_act_range=high_act_range,
        )
        if save_path is not None:
            fig.savefig(save_path, bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    counts, _ = np.histogram(activation_rel, bins=bin_edges, density=True)
    mean_spec_per_bin = np.full(len(bin_centers), np.nan, dtype=np.float32)
    for bin_idx in range(len(bin_centers)):
        in_bin = (activation_rel >= bin_edges[bin_idx]) & (activation_rel < bin_edges[bin_idx + 1])
        if bin_idx == len(bin_centers) - 1:
            in_bin = (activation_rel >= bin_edges[bin_idx]) & (activation_rel <= bin_edges[bin_idx + 1])
        if np.any(in_bin):
            mean_spec_per_bin[bin_idx] = float(specificity[in_bin].mean())

    widths = np.diff(bin_edges)
    ax_density.bar(
        bin_centers,
        counts,
        width=widths,
        align='center',
        color='#8ea4c8',
        edgecolor='none',
        alpha=0.95,
    )
    ax_density.set_ylabel('Density')
    ax_density.set_xlim(0.0, 1.0)
    ax_density.grid(axis='y', alpha=0.2)

    ax_density.text(
        0.99,
        0.97,
        'Higher activating examples are rarer,\nbut tend to be more specific.',
        transform=ax_density.transAxes,
        va='top',
        ha='right',
        fontsize=9,
        bbox={'facecolor': 'white', 'alpha': 0.75, 'edgecolor': 'none'},
    )

    _plot_mean_specificity_line(
        ax_cond,
        bin_centers,
        mean_spec_per_bin,
        label=f'{normalized_target} specificity',
    )
    ax_cond.set_xlabel(_activation_axis_label(activation_clip_quantile))
    _format_active_activation_xaxis(ax_cond)
    ax_cond.legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        fontsize=9,
    )

    per_image_max, n_images_total = _per_image_relative_activations(
        meta_df,
        features,
        feature_id,
        normalize_over=normalize_over,
        activation_threshold=activation_threshold,
        activation_clip_quantile=activation_clip_quantile,
    )
    _print_image_activation_stats(
        feature_id,
        per_image_max,
        n_images_total,
        low_act_range=low_act_range,
        high_act_range=high_act_range,
    )

    if show_examples:
        ax_examples = fig.add_subplot(gs[2, 0])
        ax_examples.axis('off')

        low_indices = _select_example_image_indices_from_per_image(
            per_image_max,
            activation_range=low_act_range,
            n_images=n_example_images,
        )
        high_indices = _select_example_image_indices_from_per_image(
            per_image_max,
            activation_range=high_act_range,
            n_images=n_example_images,
        )

        path_map = _resolve_image_paths(meta_df, dataset_root)

        if low_indices or high_indices:
            from analysis.viz.vis_heatmaps import visualize_feature_heatmaps

            for label, indices in (
                ('low', low_indices),
                ('high', high_indices),
            ):
                if not indices:
                    continue
                image_paths = [path_map[idx] for idx in indices if idx in path_map]
                valid_indices = [idx for idx in indices if idx in path_map]
                if not valid_indices:
                    continue
                visualize_feature_heatmaps(
                    meta=meta_df,
                    features=features,
                    image_indices=valid_indices,
                    image_paths=image_paths,
                    feature_ids=[int(feature_id)],
                    crop_size=crop_size,
                    show_mask=True,
                    save_dir=example_save_dir,
                    file_prefix=f'act_dist_{label}_',
                    show_img=True,
                    dataset_root=str(dataset_root),
                    dataset=dataset,
                )

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def _rgb_to_mpl_color(rgb: np.ndarray) -> tuple[float, float, float]:
    return tuple((np.asarray(rgb, dtype=np.float32) / 255.0).tolist())


def distortion_group_colors(dataset: str) -> dict[str, tuple[float, float, float]]:
    """Return matplotlib RGB colors for each ``dist_group`` label."""
    if dataset == 'QGround':
        colors: dict[str, tuple[float, float, float]] = {
            'background': _BACKGROUND_DIST_GROUP_COLOR,
        }
        for name, rgb in QGROUND_DISTORTION_TYPES.items():
            colors[name] = _rgb_to_mpl_color(rgb)
        return colors

    if dataset == 'SRGround':
        colors = {
            'background': _BACKGROUND_DIST_GROUP_COLOR,
            'no_distortion': (0.35, 0.35, 0.35),
        }
        for name, rgb in SRGROUND_DISTORTION_TYPES.items():
            colors[name] = _rgb_to_mpl_color(rgb)
        return colors

    raise ValueError(f'Unsupported dataset for distortion_group_colors: {dataset!r}')


def _category_color(
    category: str,
    palette: dict[str, tuple[float, float, float]],
) -> tuple[float, float, float]:
    key = str(category).strip()
    if key in palette:
        return palette[key]
    return (0.6, 0.6, 0.6)


def _ordered_categories(
    categories: np.ndarray,
    dataset: str,
) -> list[str]:
    palette = distortion_group_colors(dataset)
    preferred = list(palette.keys())
    present = sorted({str(c) for c in categories})
    ordered = [cat for cat in preferred if cat in present]
    ordered.extend(cat for cat in present if cat not in ordered)
    return ordered


def prepare_active_patch_data_by_category(
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    *,
    category_col: str = 'dist_group',
    activation_threshold: float = 0.0,
    normalize_over: NormalizeOver = 'active',
    activation_clip_quantile: Optional[float] = None,
    max_points: Optional[int] = 200_000,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, object]:
    """Collect normalized activations and ``dist_group`` labels for active patches."""
    if category_col not in meta_df.columns:
        raise ValueError(f"meta_df must contain '{category_col}'.")

    activations = _feature_activations(features, feature_id)
    active_mask = activations > float(activation_threshold)
    n_total = int(len(activations))
    n_active = int(active_mask.sum())
    zero_fraction = 1.0 - (n_active / n_total) if n_total else 1.0

    if n_active == 0:
        return {
            'activation_rel': np.array([], dtype=np.float32),
            'categories': np.array([], dtype=object),
            'image_idx': np.array([], dtype=np.int64),
            'n_total': n_total,
            'n_active': n_active,
            'zero_fraction': zero_fraction,
            'max_activation': 0.0,
            'norm_scale': 0.0,
        }

    activation_rel, norm_scale = _relative_active_activations(
        activations,
        active_mask,
        normalize_over=normalize_over,
        activation_clip_quantile=activation_clip_quantile,
    )
    categories = meta_df.loc[active_mask, category_col].astype(str).to_numpy()
    image_idx = meta_df.loc[active_mask, 'image_idx'].to_numpy(dtype=np.int64)

    if max_points is not None and len(activation_rel) > int(max_points):
        rng = rng or np.random.default_rng(0)
        keep = rng.choice(len(activation_rel), size=int(max_points), replace=False)
        activation_rel = activation_rel[keep]
        categories = categories[keep]
        image_idx = image_idx[keep]

    return {
        'activation_rel': activation_rel,
        'categories': categories,
        'image_idx': image_idx,
        'n_total': n_total,
        'n_active': n_active,
        'zero_fraction': zero_fraction,
        'max_activation': float(norm_scale),
        'norm_scale': float(norm_scale),
    }


def compute_category_bin_proportions(
    activation_rel: np.ndarray,
    categories: np.ndarray,
    *,
    category_order: list[str],
    n_bins: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return bin edges, bin centers, stacked density per category, and conditional proportions."""
    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = float(bin_edges[1] - bin_edges[0])
    n_categories = len(category_order)
    n_bin = len(bin_centers)

    counts = np.zeros((n_categories, n_bin), dtype=np.float64)
    cat_to_idx = {cat: idx for idx, cat in enumerate(category_order)}

    for value, category in zip(activation_rel, categories):
        cat_key = str(category)
        bin_idx = int(np.searchsorted(bin_edges, float(value), side='right') - 1)
        bin_idx = min(max(bin_idx, 0), n_bin - 1)
        if cat_key not in cat_to_idx:
            continue
        counts[cat_to_idx[cat_key], bin_idx] += 1.0

    total = float(len(activation_rel))
    density = counts / max(total * bin_width, 1e-12)

    col_sums = counts.sum(axis=0)
    proportions = np.zeros_like(counts)
    for bin_idx in range(n_bin):
        if col_sums[bin_idx] > 0:
            proportions[:, bin_idx] = counts[:, bin_idx] / col_sums[bin_idx]

    return bin_edges, bin_centers, density, proportions, col_sums


def _collect_category_layers(
    matrix: np.ndarray,
    category_order: list[str],
    palette: dict[str, tuple[float, float, float]],
    categories_present: set[str],
) -> tuple[np.ndarray, list[tuple[float, float, float]], list[str]]:
    """Select category rows with any mass for stacked plots."""
    layer_indices: list[int] = []
    layer_colors: list[tuple[float, float, float]] = []
    layer_labels: list[str] = []

    for cat_idx, cat in enumerate(category_order):
        if cat not in categories_present:
            continue
        series = matrix[cat_idx]
        if not np.any(series > 0):
            continue
        layer_indices.append(cat_idx)
        layer_colors.append(_category_color(cat, palette))
        layer_labels.append(cat)

    if not layer_indices:
        return np.zeros((0, matrix.shape[1]), dtype=np.float64), [], []

    return matrix[layer_indices], layer_colors, layer_labels


def _plot_stacked_category_density(
    ax: plt.Axes,
    bin_centers: np.ndarray,
    bin_edges: np.ndarray,
    density: np.ndarray,
    category_order: list[str],
    palette: dict[str, tuple[float, float, float]],
    *,
    categories_present: set[str],
    smooth: bool = True,
) -> None:
    """Stacked activation density colored by ``dist_group``."""
    stacked, layer_colors, _layer_labels = _collect_category_layers(
        density,
        category_order,
        palette,
        categories_present,
    )
    if stacked.shape[0] == 0:
        widths = np.diff(bin_edges)
        ax.bar(
            bin_centers,
            np.zeros(len(bin_centers)),
            width=widths,
            align='center',
            color='#8ea4c8',
            edgecolor='none',
            alpha=0.95,
        )
        return

    if smooth and len(bin_centers) >= 2:
        x_plot, stacked_plot = _interp_stacked_values(bin_centers, stacked)
        layers_plot = [stacked_plot[i] for i in range(stacked_plot.shape[0])]
        ax.stackplot(
            x_plot,
            *layers_plot,
            colors=layer_colors,
            baseline='zero',
            edgecolor='none',
            alpha=0.95,
        )
        ax.set_xlim(0.0, 1.0)
        ymax = float(np.sum(stacked_plot, axis=0).max())
        ax.set_ylim(0.0, ymax * 1.05 if ymax > 0 else 1.0)
        return

    widths = np.diff(bin_edges)
    bottom = np.zeros(len(bin_centers), dtype=np.float64)
    for layer_idx in range(stacked.shape[0]):
        ax.bar(
            bin_centers,
            stacked[layer_idx],
            width=widths,
            align='center',
            bottom=bottom,
            color=layer_colors[layer_idx],
            edgecolor='none',
            alpha=0.95,
        )
        bottom += stacked[layer_idx]


def _interp_on_fine_grid(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_fine: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation onto a finer grid for smooth line/stack plots."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) < 2:
        return x_arr, y_arr
    n_points = int(n_fine) if n_fine is not None else max(400, len(x_arr) * 4)
    x_fine = np.linspace(float(x_arr[0]), float(x_arr[-1]), n_points)
    y_fine = np.interp(x_fine, x_arr, y_arr)
    return x_fine, y_fine


def _extend_stackplot_to_unit_interval(
    x: np.ndarray,
    stacked: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepend x=0 and append x=1 with nearest-bin proportions at the edges."""
    x_arr = np.asarray(x, dtype=np.float64)
    props = np.asarray(stacked, dtype=np.float64)
    x_ext = np.concatenate(([0.0], x_arr, [1.0]))
    props_ext = np.hstack([props[:, :1], props, props[:, -1:]])
    return x_ext, props_ext


def _interp_stacked_proportions(
    bin_centers: np.ndarray,
    proportions: np.ndarray,
    *,
    n_fine: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate conditional proportions and renormalize so layers sum to 1."""
    x_ext, props_ext = _extend_stackplot_to_unit_interval(bin_centers, proportions)
    if len(x_ext) < 2:
        return x_ext, props_ext

    n_points = int(n_fine) if n_fine is not None else max(400, len(bin_centers) * 4)
    x_fine = np.linspace(0.0, 1.0, n_points)
    props_fine = np.vstack([np.interp(x_fine, x_ext, props_ext[i]) for i in range(props_ext.shape[0])])

    col_sums = props_fine.sum(axis=0)
    nonzero = col_sums > 1e-12
    props_fine[:, nonzero] /= col_sums[nonzero]

    return x_fine, props_fine


def _interp_stacked_values(
    bin_centers: np.ndarray,
    stacked: np.ndarray,
    *,
    n_fine: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate stacked density layers on [0, 1] without renormalizing."""
    x_ext, values_ext = _extend_stackplot_to_unit_interval(bin_centers, stacked)
    if len(x_ext) < 2:
        return x_ext, values_ext

    n_points = int(n_fine) if n_fine is not None else max(400, len(bin_centers) * 4)
    x_fine = np.linspace(0.0, 1.0, n_points)
    values_fine = np.vstack([np.interp(x_fine, x_ext, values_ext[i]) for i in range(values_ext.shape[0])])
    values_fine = np.maximum(values_fine, 0.0)
    return x_fine, values_fine


def _plot_conditional_distribution_strip(
    ax: plt.Axes,
    bin_centers: np.ndarray,
    proportions: np.ndarray,
    category_order: list[str],
    palette: dict[str, tuple[float, float, float]],
    *,
    categories_present: set[str],
    smooth: bool = True,
) -> list[Patch]:
    """Stacked conditional distribution P(dist_group | activation bin)."""
    stacked, layer_colors, layer_labels = _collect_category_layers(
        proportions,
        category_order,
        palette,
        categories_present,
    )

    if stacked.shape[0] == 0:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        ax.set_ylabel('Conditional\ndistribution', fontsize=9)
        return []

    if smooth and len(bin_centers) >= 2:
        x_plot, props_fine = _interp_stacked_proportions(bin_centers, stacked)
        layers_plot = [props_fine[i] for i in range(props_fine.shape[0])]
    else:
        x_plot, stacked_ext = _extend_stackplot_to_unit_interval(bin_centers, stacked)
        layers_plot = [stacked_ext[i] for i in range(stacked_ext.shape[0])]

    ax.stackplot(
        x_plot,
        *layers_plot,
        colors=layer_colors,
        labels=layer_labels,
        baseline='zero',
        edgecolor='none',
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.set_ylabel('Conditional\ndistribution', fontsize=9)

    return [
        Patch(facecolor=color, edgecolor='none', label=label)
        for color, label in zip(layer_colors, layer_labels)
    ]


def _plot_mean_specificity_line(
    ax: plt.Axes,
    bin_centers: np.ndarray,
    mean_specificity: np.ndarray,
    *,
    label: str = 'Mean specificity',
    color: str = '#7b2cbf',
) -> None:
    valid = np.isfinite(mean_specificity)
    if not np.any(valid):
        return
    ax.plot(
        bin_centers[valid],
        mean_specificity[valid],
        color=color,
        linewidth=1.8,
        marker='o',
        markersize=3.5,
        label=label,
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel('Mean\nspecificity', fontsize=9)
    ax.grid(axis='y', alpha=0.2)


def plot_feature_activation_distribution_by_dist_group(
    *,
    meta_df: pd.DataFrame,
    features: FeatureMatrix,
    feature_id: int,
    target_dist_type: str,
    dataset: str,
    dataset_root: str | Path,
    activation_threshold: float = 0.0,
    normalize_over: NormalizeOver = 'active',
    activation_clip_quantile: Optional[float] = None,
    category_col: str = 'dist_group',
    n_bins: int = 80,
    n_example_images: int = 4,
    low_act_range: Tuple[float, float] = (0.05, 0.18),
    high_act_range: Tuple[float, float] = (0.4, 0.95),
    crop_size: int = 512,
    max_points_for_plot: Optional[int] = 200_000,
    smooth_curves: bool = True,
    save_path: Optional[str | Path] = None,
    show: bool = True,
    show_examples: bool = True,
    example_save_dir: Optional[str] = None,
) -> plt.Figure:
    """Plot activation density stacked by ``dist_group`` (Anthropic-style categorical layout)."""
    normalized_target = normalize_target_dist_type(target_dist_type, dataset)
    patch_data = prepare_active_patch_data_by_category(
        meta_df,
        features,
        feature_id,
        category_col=category_col,
        activation_threshold=activation_threshold,
        normalize_over=normalize_over,
        activation_clip_quantile=activation_clip_quantile,
        max_points=max_points_for_plot,
    )

    activation_rel = np.asarray(patch_data['activation_rel'], dtype=np.float32)
    categories = np.asarray(patch_data['categories'])

    palette = distortion_group_colors(dataset)
    category_order = _ordered_categories(categories, dataset)

    fig = plt.figure(figsize=(12, 10))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3.0, 0.5], hspace=0.25)
    ax_density = fig.add_subplot(gs[0, 0])
    ax_cond = fig.add_subplot(gs[1, 0], sharex=ax_density)

    title = (
        f'Feature activation distributions for {normalized_target} '
        f'F#{int(feature_id)} ({dataset})'
    )
    fig.suptitle(title, fontsize=14, y=0.98)

    if activation_rel.size == 0:
        ax_density.text(
            0.5,
            0.5,
            'No active patches for this feature.',
            ha='center',
            va='center',
            transform=ax_density.transAxes,
        )
        ax_density.set_xlim(0.0, 1.0)
        ax_density.set_ylabel('Density')
        _, n_images_total = _per_image_relative_activations(
            meta_df,
            features,
            feature_id,
            normalize_over=normalize_over,
            activation_threshold=activation_threshold,
            activation_clip_quantile=activation_clip_quantile,
        )
        _print_image_activation_stats(
            feature_id,
            {},
            n_images_total,
            low_act_range=low_act_range,
            high_act_range=high_act_range,
        )
        if save_path is not None:
            fig.savefig(save_path, bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    bin_edges, bin_centers, density, proportions, _col_sums = compute_category_bin_proportions(
        activation_rel,
        categories,
        category_order=category_order,
        n_bins=n_bins,
    )
    _plot_stacked_category_density(
        ax_density,
        bin_centers,
        bin_edges,
        density,
        category_order,
        palette,
        categories_present=set(categories),
        smooth=smooth_curves,
    )
    ax_density.set_ylabel('Density')
    ax_density.set_xlim(0.0, 1.0)
    ax_density.grid(axis='y', alpha=0.2)
    plt.setp(ax_density.get_xticklabels(), visible=False)

    ax_density.text(
        0.99,
        0.97,
        'Higher activating examples are rarer,\nbut tend to be more specific.',
        transform=ax_density.transAxes,
        va='top',
        ha='right',
        fontsize=9,
        bbox={'facecolor': 'white', 'alpha': 0.75, 'edgecolor': 'none'},
    )

    legend_handles = _plot_conditional_distribution_strip(
        ax_cond,
        bin_centers,
        proportions,
        category_order,
        palette,
        categories_present=set(categories),
        smooth=smooth_curves,
    )
    ax_cond.set_xlabel(_activation_axis_label(activation_clip_quantile))
    _format_active_activation_xaxis(ax_cond)
    if legend_handles:
        ax_cond.legend(
            handles=legend_handles,
            title='Distortion group',
            loc='upper left',
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            fontsize=9,
        )

    per_image_max, n_images_total = _per_image_relative_activations(
        meta_df,
        features,
        feature_id,
        normalize_over=normalize_over,
        activation_threshold=activation_threshold,
        activation_clip_quantile=activation_clip_quantile,
    )
    _print_image_activation_stats(
        feature_id,
        per_image_max,
        n_images_total,
        low_act_range=low_act_range,
        high_act_range=high_act_range,
    )

    if show_examples:
        save_activation_spectrum_heatmaps(
            meta_df,
            features,
            feature_id,
            dataset=dataset,
            dataset_root=dataset_root,
            crop_size=crop_size,
            save_dir=example_save_dir,
            show_img=True,
            activation_threshold=activation_threshold,
            normalize_over=normalize_over,
            activation_clip_quantile=activation_clip_quantile,
            low_act_range=low_act_range,
            high_act_range=high_act_range,
            n_images=n_example_images,
        )

    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
