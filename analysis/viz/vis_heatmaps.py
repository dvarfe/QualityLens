"""
Визуализация тепловых карт SAE-признаков поверх изображений KADID-10k.
"""

import io
import math
import re as _re
from pathlib import Path

from analysis.features.feature_indexing import FeatureMatrix
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Union
from IPython.display import display

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from torchvision import transforms

from overcomplete.visualization.plot_utils import show, interpolate_cv2, get_image_dimensions
from overcomplete.visualization.cmaps import VIRIDIS_ALPHA, TAB10_ALPHA

from analysis.datasets import (
    QGROUND_DISTORTION_TYPES,
    SRGROUND_DISTORTION_TYPES,
    SRGROUND_LEGEND_LABELS,
    annotation_mask_rgb_for_meta_row,
    available_distortions,
    distortion_types_mapping,
    get_srground_rgb_mask,
    infer_spatial_mask_dataset,
)

# Show per-image filenames (and distortion subtitles where enabled) under heatmap panels.
SHOW_HEATMAP_IMAGE_TITLES = False

MASK_LEGEND_FONTSIZE = 14
MASK_LEGEND_HANDLE_HEIGHT = 1.15
MASK_LEGEND_HANDLE_LENGTH = 1.55
SHOW_HEATMAP_OVERLAY_LABEL = "Show heatmap overlay"


def _get_distortion_info(img_path: str):
    """
    По имени файла KADID (I04_07_05.png) возвращает
    (distortion_name, distortion_group) или (None, None) для оригиналов.
    """
    name = Path(img_path).name
    m = _re.match(r'I\d+_(\d+)_(\d+)\.png$', name, _re.IGNORECASE)
    if m:
        dist_id = int(m.group(1))
        dist_name = distortion_types_mapping.get(dist_id, f'dist_{dist_id}')
        dist_group = available_distortions.get(dist_name, '?')
        return dist_name, dist_group
    return None, None


def _get_original_path(distorted_path: str) -> Optional[str]:
    """
    Из пути к искажённому изображению KADID (I04_07_05.png)
    возвращает путь к оригиналу (I04.png).
    """
    p = Path(distorted_path)
    match = _re.match(r'(I\d+)_\d+_\d+\.png$', p.name, _re.IGNORECASE)
    if match:
        return str(p.parent / f'{match.group(1)}.png')

    # Local-KADID presaved naming: I04_001_dist.png -> I04.png
    local_match = _re.match(r'(I\d+)_\d+_dist\.png$', p.name, _re.IGNORECASE)
    if local_match:
        return str(p.parent / f'{local_match.group(1)}.png')

    return None


def _meta_path_value(meta_row: Optional[pd.Series], column_name: str) -> Optional[str]:
    if meta_row is None or column_name not in meta_row:
        return None
    value = meta_row.get(column_name)
    if value is None or pd.isna(value):
        return None

    value_str = str(value).strip()
    return value_str or None


def _build_image_title(
    img_path: str,
    meta_row: Optional[pd.Series] = None,
    *,
    include_filename: bool | None = None,
    include_distortion_subtitle: bool = True,
) -> str:
    show_filename = SHOW_HEATMAP_IMAGE_TITLES if include_filename is None else include_filename
    title_lines: list[str] = []
    if show_filename:
        title_lines.append(Path(img_path).name)

    if include_distortion_subtitle:
        dist_name = _meta_path_value(meta_row, 'dist_type')
        dist_group = _meta_path_value(meta_row, 'dist_group')
        if dist_name and dist_name.lower() != 'background':
            if dist_group and dist_group != dist_name:
                title_lines.append(f'{dist_name} [{dist_group}]')
            else:
                title_lines.append(dist_name)
        elif meta_row is not None:
            ann_id = _meta_path_value(meta_row, 'qground_ann_id')
            if ann_id:
                title_lines.append(f'ann {ann_id}')

    return '\n'.join(title_lines)


def _set_image_subplot_title(
    ax,
    img_path: str,
    meta_row: Optional[pd.Series] = None,
    *,
    include_filename: bool | None = None,
    include_distortion_subtitle: bool = True,
) -> None:
    title = _build_image_title(
        img_path,
        meta_row,
        include_filename=include_filename,
        include_distortion_subtitle=include_distortion_subtitle,
    )
    if title:
        ax.set_title(title, fontsize=10)


def _build_meta_lookup(meta: pd.DataFrame) -> dict[int, pd.Series]:
    if 'image_idx' not in meta.columns:
        return {}

    first_rows = meta.groupby('image_idx', sort=False).first()
    lookup: dict[int, pd.Series] = {}
    for image_idx, row in first_rows.iterrows():
        try:
            lookup[int(image_idx)] = row
        except (TypeError, ValueError):
            continue
    return lookup


FigureSaveResult = Union[str, bytes, None]
HeatmapBackend = Literal['matplotlib', 'plotly']
HeatmapPlotlyLayout = Literal['grid', 'compact']


@dataclass
class HeatmapBatch:
    imgs_list: List[torch.Tensor]
    codes_tensor: torch.Tensor
    image_names: List[str]
    meta_rows: List[Optional[pd.Series]]
    inner_dim: int
    orig_tensors: List[Optional[torch.Tensor]]
    mask_rgb_list: List[Optional[np.ndarray]]
    has_annotation_masks: bool
    mask_dataset: Optional[str]


def _prepare_heatmap_batch(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    image_indices: List[int],
    images: List[Image.Image],
    image_names: List[str],
    *,
    patches_per_image: Optional[int] = None,
    crop_size: int = 224,
    show_mask: bool = True,
    preprocess: Optional[object] = None,
    dataset_root: Optional[str] = None,
    dataset: Optional[str] = None,
) -> HeatmapBatch:
    codes = features.codes
    inner_dim = codes.shape[1]

    if patches_per_image is None:
        patches_per_image = int(meta['patch_idx'].max()) + 1

    spatial = int(math.isqrt(patches_per_image))
    assert spatial * spatial == patches_per_image, (
        f"Число патчей {patches_per_image} не является точным квадратом — "
        f"проверьте crop_size или слой модели"
    )

    if preprocess is None:
        preprocess = transforms.Compose(
            [
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
            ]
        )

    imgs_list = [preprocess(img.convert('RGB')) for img in images]
    meta_lookup = _build_meta_lookup(meta)
    meta_rows = [meta_lookup.get(int(img_idx)) for img_idx in image_indices]

    orig_tensors: List[Optional[torch.Tensor]] = []
    mask_rgb_list: List[Optional[np.ndarray]] = []
    has_annotation_masks = False
    mask_dataset = dataset
    if show_mask:
        for img_name, meta_row in zip(image_names, meta_rows):
            orig_path = _get_original_path(img_name) or _meta_path_value(meta_row, 'original_img_path')
            if orig_path and Path(orig_path).exists():
                orig_tensors.append(preprocess(Image.open(orig_path).convert('RGB')))
            else:
                orig_tensors.append(None)

            row_dataset = mask_dataset or infer_spatial_mask_dataset(meta_row)
            mask_rgb = None
            if dataset_root is not None and row_dataset in {'QGround', 'SRGround'}:
                mask_rgb = annotation_mask_rgb_for_meta_row(
                    meta_row,
                    dataset_root=dataset_root,
                    dataset=row_dataset,
                    crop_size=crop_size,
                    full_frame=True,
                )
            if mask_rgb is not None:
                has_annotation_masks = True
            mask_rgb_list.append(mask_rgb)
        if mask_dataset is None and meta_rows:
            mask_dataset = infer_spatial_mask_dataset(meta_rows[0]) or 'QGround'

    image_idx_arr = meta['image_idx'].values
    codes_list = []
    for img_idx in image_indices:
        mask = image_idx_arr == img_idx
        codes_list.append(codes[mask].toarray().astype(np.float32))

    codes_np = np.stack(codes_list)
    codes_tensor = torch.from_numpy(codes_np).view(
        len(image_indices), spatial, spatial, inner_dim
    )

    return HeatmapBatch(
        imgs_list=imgs_list,
        codes_tensor=codes_tensor,
        image_names=image_names,
        meta_rows=meta_rows,
        inner_dim=inner_dim,
        orig_tensors=orig_tensors,
        mask_rgb_list=mask_rgb_list,
        has_annotation_masks=has_annotation_masks,
        mask_dataset=mask_dataset,
    )


def _append_plotly_artifact(
    artifacts: List[Dict[str, object]],
    *,
    kind: str,
    feature_id: int,
    figure_json: dict,
) -> None:
    artifacts.append(
        {
            'kind': kind,
            'feature_id': str(feature_id),
            'figure': figure_json,
        }
    )


def _finalize_figure(
    fig,
    *,
    save_path: Optional[str],
    save_ext: str = 'png',
    show_img: bool,
    dpi: int = 200,
    **savefig_kw,
) -> FigureSaveResult:
    """Save figure to disk, return PNG bytes, or only display (notebook)."""
    if save_path is not None:
        save_path_obj = Path(save_path)
        save_path_obj.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path_obj, format=save_ext, dpi=dpi, bbox_inches='tight', **savefig_kw)
        result: FigureSaveResult = str(save_path_obj)
    elif show_img:
        result = None
    else:
        buffer = io.BytesIO()
        fig.savefig(buffer, format=save_ext, dpi=dpi, bbox_inches='tight', **savefig_kw)
        result = buffer.getvalue()

    if show_img:
        display(fig)

    plt.close(fig)
    return result


def _append_heatmap_artifact(
    artifacts: List[Dict[str, object]],
    *,
    kind: str,
    feature_id: int,
    saved: FigureSaveResult,
) -> None:
    if saved is None:
        return
    entry: Dict[str, object] = {'kind': kind, 'feature_id': str(feature_id)}
    if isinstance(saved, bytes):
        entry['bytes'] = saved
    else:
        entry['path'] = saved
    artifacts.append(entry)


def _plot_heatmap_grid(
    imgs_list: List[torch.Tensor],
    codes_tensor: torch.Tensor,
    feature_col: int,
    image_paths: List[str],
    img_size_inches: float = 4.0,
    meta_rows: Optional[List[Optional[pd.Series]]] = None,
    save_path: Optional[str] = None,
    save_ext: str = 'svg',
    show_img: bool = True,
    *,
    title_feature_id: int | None = None,
) -> FigureSaveResult:
    """
    Рисует сетку overlay-хитмапов для одного feature_id.

    Параметры
    ----------
    imgs_list      : список тензоров изображений (C, H, W)
    codes_tensor   : тензор активаций (B, spatial, spatial, inner_dim)
    feature_id     : индекс признака SAE
    image_paths    : пути к PNG-файлам (для заголовков)
    img_size_inches: размер одной ячейки в дюймах
    """
    B = len(imgs_list)
    inner_concepts = codes_tensor.shape[-1]
    # cols = min(B, 5)
    cols = B
    # rows = math.ceil(B / cols)
    rows = 1

    display_id = int(title_feature_id) if title_feature_id is not None else int(feature_col)
    if inner_concepts < 10:
        cmap = TAB10_ALPHA[display_id % len(TAB10_ALPHA)]
    else:
        cmap = VIRIDIS_ALPHA

    if meta_rows is None:
        meta_rows = [None] * B

    fig, axes = plt.subplots(rows, cols,
                             figsize=(img_size_inches * cols, img_size_inches * rows * 1.25))
    axes_flat = np.array(axes).flatten() if B > 1 else [axes]

    for ax, img_t, code_row, img_path, meta_row in zip(axes_flat, imgs_list, codes_tensor, image_paths, meta_rows):
        plt.sca(ax)
        width, height = get_image_dimensions(img_t)
        heatmap_patch = code_row[:, :, feature_col]
        if isinstance(heatmap_patch, torch.Tensor):
            heatmap_patch = heatmap_patch.numpy()
        heatmap = interpolate_cv2(heatmap_patch, (width, height))
        show(img_t)
        show(heatmap, cmap=cmap, alpha=1.0)
        _set_image_subplot_title(ax, img_path, meta_row)
        ax.axis('off')

    for ax in axes_flat[B:]:
        ax.axis('off')

    fig.suptitle(f'Feature {display_id}', fontsize=13, x=0.5, ha='center')
    plt.tight_layout()
    return _finalize_figure(fig, save_path=save_path, save_ext=save_ext, show_img=show_img)


def _plot_diff_grid(
    imgs_list: List[torch.Tensor],
    orig_tensors: List[Optional[torch.Tensor]],
    feature_id: int,
    image_paths: List[str],
    img_size_inches: float = 4.0,
    meta_rows: Optional[List[Optional[pd.Series]]] = None,
    save_path: Optional[str] = None,
    save_ext: str = 'svg',
    show_img: bool = True,
) -> FigureSaveResult:
    """
    Рисует сетку |distorted − original| для одного feature_id.

    Параметры
    ----------
    imgs_list      : список тензоров искажённых изображений (C, H, W)
    orig_tensors   : список тензоров оригиналов (или None, если файл не найден)
    feature_id     : индекс признака SAE (для заголовка)
    image_paths    : пути к PNG-файлам (для заголовков)
    img_size_inches: размер одной ячейки в дюймах
    """
    B = len(imgs_list)
    fig_diff, axes = plt.subplots(1, B, figsize=(img_size_inches * B, img_size_inches * 1.25))
    if B == 1:
        axes = [axes]
    if meta_rows is None:
        meta_rows = [None] * B

    for ax, dist_t, orig_t, img_path, meta_row in zip(axes, imgs_list, orig_tensors, image_paths, meta_rows):
        if orig_t is not None:
            diff = (dist_t.float() - orig_t.float()).abs()
            diff_np = diff.permute(1, 2, 0).numpy().mean(axis=-1)
            im = ax.imshow(diff_np, vmin=0, vmax=1)
            fig_diff.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            _set_image_subplot_title(ax, img_path, meta_row)
        else:
            ax.text(0.5, 0.5, 'original not found', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9)
        ax.axis('off')
    fig_diff.suptitle(f'|distorted − original|  (feature {feature_id})',
                      fontsize=12, x=0.5, ha='center')
    plt.tight_layout()
    return _finalize_figure(fig_diff, save_path=save_path, save_ext=save_ext, show_img=show_img)


def annotation_mask_legend_handles(
    dataset: str,
    *,
    mask_rgb_list: Optional[List[Optional[np.ndarray]]] = None,
) -> list[Patch]:
    if dataset == 'SRGround':
        return srground_legend_handles(mask_rgb_list)
    if dataset == 'QGround':
        handles = [Patch(facecolor='black', edgecolor='none', label='background')]
        for label_name, rgb in QGROUND_DISTORTION_TYPES.items():
            color = tuple((np.asarray(rgb, dtype=np.float32) / 255.0).tolist())
            handles.append(Patch(facecolor=color, edgecolor='none', label=label_name))
        return handles
    return [Patch(facecolor='black', edgecolor='none', label='background')]


def _plot_annotation_mask_grid(
    mask_rgb_list: List[Optional[np.ndarray]],
    feature_id: int,
    image_paths: List[str],
    *,
    dataset: str,
    crop_size: int,
    img_size_inches: float = 4.0,
    meta_rows: Optional[List[Optional[pd.Series]]] = None,
    save_path: Optional[str] = None,
    save_ext: str = 'svg',
    show_img: bool = True,
) -> FigureSaveResult:
    """Plot GT annotation masks (QGround PNG or SRGround synthesized RGB) in one row."""
    B = len(mask_rgb_list)
    fig, axes = plt.subplots(1, B, figsize=(img_size_inches * B, img_size_inches * 1.35))
    if B == 1:
        axes = [axes]
    if meta_rows is None:
        meta_rows = [None] * B

    for ax, mask_rgb, img_path, meta_row in zip(axes, mask_rgb_list, image_paths, meta_rows):
        if mask_rgb is not None:
            ax.imshow(mask_rgb)
            height, width = mask_rgb.shape[:2]
            rect_size = float(crop_size)
            rect_x = (width - rect_size) / 2.0
            rect_y = (height - rect_size) / 2.0
            ax.add_patch(
                Rectangle(
                    (rect_x, rect_y),
                    rect_size,
                    rect_size,
                    fill=False,
                    edgecolor='black',
                    linewidth=2.0,
                    linestyle='--',
                )
            )
            _set_image_subplot_title(ax, img_path, meta_row)
        else:
            ax.text(
                0.5,
                0.5,
                f'{dataset} annotation mask not found',
                ha='center',
                va='center',
                transform=ax.transAxes,
                fontsize=9,
            )
        ax.axis('off')

    _add_mask_legend(
        fig,
        annotation_mask_legend_handles(dataset, mask_rgb_list=mask_rgb_list),
    )
    fig.suptitle(f'{dataset} annotation mask (feature {feature_id})', fontsize=12, x=0.5, ha='center')
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return _finalize_figure(fig, save_path=save_path, save_ext=save_ext, show_img=show_img)


def _plot_qground_mask_grid(
    mask_paths: List[Optional[str]],
    feature_id: int,
    image_paths: List[str],
    crop_size: int,
    img_size_inches: float = 4.0,
    meta_rows: Optional[List[Optional[pd.Series]]] = None,
    save_path: Optional[str] = None,
    save_ext: str = 'svg',
    show_img: bool = True,
    *,
    dataset_root: str | None = None,
) -> FigureSaveResult:
    """Backward-compatible wrapper around :func:`_plot_annotation_mask_grid`."""
    if meta_rows is None:
        meta_rows = [None] * len(mask_paths)
    if dataset_root is None:
        raise ValueError('dataset_root is required for QGround mask visualization')
    mask_rgb_list = [
        annotation_mask_rgb_for_meta_row(
            meta_row,
            dataset_root=dataset_root,
            dataset='QGround',
        )
        for meta_row in meta_rows
    ]
    return _plot_annotation_mask_grid(
        mask_rgb_list,
        feature_id,
        image_paths,
        dataset='QGround',
        crop_size=crop_size,
        img_size_inches=img_size_inches,
        meta_rows=meta_rows,
        save_path=save_path,
        save_ext=save_ext,
        show_img=show_img,
    )


def _add_mask_legend(fig, handles: list[Patch], *, ncol: int = 3) -> None:
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=MASK_LEGEND_FONTSIZE,
        handleheight=MASK_LEGEND_HANDLE_HEIGHT,
        handlelength=MASK_LEGEND_HANDLE_LENGTH,
        labelspacing=0.55,
        borderpad=0.4,
    )


def srground_legend_handles(
    mask_rgb_list: Optional[List[Optional[np.ndarray]]] = None,
) -> list[Patch]:
    """Legend entries for distortion classes present in plotted SRGround RGB masks."""
    present: set[str] | None = None
    if mask_rgb_list is not None:
        present = set()
        for mask_rgb in mask_rgb_list:
            if mask_rgb is None:
                continue
            for dist_name, rgb in SRGROUND_DISTORTION_TYPES.items():
                if np.isclose(mask_rgb, rgb, rtol=0.2, atol=20).any():
                    present.add(dist_name)

    handles = [Patch(facecolor='black', edgecolor='none', label='background')]
    for dist_name, rgb in SRGROUND_DISTORTION_TYPES.items():
        if present is not None and dist_name not in present:
            continue
        color = tuple((np.asarray(rgb, dtype=np.float32) / 255.0).tolist())
        label = SRGROUND_LEGEND_LABELS.get(dist_name, dist_name)
        handles.append(Patch(facecolor=color, edgecolor='none', label=label))
    return handles


def _plot_overlay_and_srground_mask_rows(
    imgs_list: List[torch.Tensor],
    codes_tensor: torch.Tensor,
    feature_col: int,
    image_paths: List[str],
    mask_rgb_list: List[Optional[np.ndarray]],
    img_size_inches: float,
    meta_rows: Optional[List[Optional[pd.Series]]],
    *,
    title_feature_id: int,
    crop_size: int,
    save_path: Optional[str] = None,
    show_img: bool = False,
) -> FigureSaveResult:
    B = len(imgs_list)
    inner_concepts = codes_tensor.shape[-1]
    display_id = int(title_feature_id)

    if inner_concepts < 10:
        cmap = TAB10_ALPHA[display_id % len(TAB10_ALPHA)]
    else:
        cmap = VIRIDIS_ALPHA

    if meta_rows is None:
        meta_rows = [None] * B

    fig, axes = plt.subplots(2, B, figsize=(img_size_inches * B, img_size_inches * 2.55))
    if B == 1:
        overlay_axes = [axes[0]]
        mask_axes = [axes[1]]
    else:
        overlay_axes = list(axes[0])
        mask_axes = list(axes[1])

    for ax, img_t, code_row, img_path, meta_row in zip(
        overlay_axes, imgs_list, codes_tensor, image_paths, meta_rows
    ):
        plt.sca(ax)
        width, height = get_image_dimensions(img_t)
        heatmap_patch = code_row[:, :, feature_col]
        if isinstance(heatmap_patch, torch.Tensor):
            heatmap_patch = heatmap_patch.numpy()
        heatmap = interpolate_cv2(heatmap_patch, (width, height))
        show(img_t)
        show(heatmap, cmap=cmap, alpha=1.0)
        _set_image_subplot_title(
            ax,
            img_path,
            meta_row,
            include_distortion_subtitle=False,
        )
        ax.axis('off')

    for ax, mask_rgb in zip(mask_axes, mask_rgb_list):
        if mask_rgb is not None:
            ax.imshow(mask_rgb)
            height, width = mask_rgb.shape[:2]
            rect_size = float(crop_size)
            rect_x = (width - rect_size) / 2.0
            rect_y = (height - rect_size) / 2.0
            ax.add_patch(
                Rectangle(
                    (rect_x, rect_y),
                    rect_size,
                    rect_size,
                    fill=False,
                    edgecolor='black',
                    linewidth=2.0,
                    linestyle='--',
                )
            )
        else:
            ax.text(
                0.5,
                0.5,
                'annotation mask not found',
                ha='center',
                va='center',
                transform=ax.transAxes,
                fontsize=9,
            )
        ax.axis('off')

    _add_mask_legend(
        fig,
        srground_legend_handles(mask_rgb_list),
    )
    fig.suptitle(f'Feature {display_id}', fontsize=13, x=0.5, ha='center')
    fig.tight_layout(rect=(0, 0.16, 1, 0.96))
    return _finalize_figure(fig, save_path=save_path, show_img=show_img)


def render_top_feature_panel_srground(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    image_indices: List[int],
    image_paths: List[str],
    feature_id: int,
    *,
    patches_per_image: Optional[int] = None,
    crop_size: int = 512,
    img_size_inches: float = 3.5,
    dataset_root: str,
    backend: HeatmapBackend = 'matplotlib',
    show_img: bool = False,
) -> bytes | dict | None:
    """Two-row panel: SAE heatmap overlays and SRGround annotation masks with legend."""
    crop_size = 512  # TODO: fix later
    pil_images = [Image.open(p).convert('RGB') for p in image_paths]
    preprocess = transforms.Compose(
        [
            transforms.CenterCrop(int(crop_size)),
            transforms.ToTensor(),
        ]
    )
    imgs_list = [preprocess(img) for img in pil_images]

    if patches_per_image is None:
        patches_per_image = int(meta['patch_idx'].max()) + 1
    spatial = int(math.isqrt(patches_per_image))
    inner_dim = features.codes.shape[1]
    image_idx_arr = meta['image_idx'].values
    codes_list = []
    for img_idx in image_indices:
        row_mask = image_idx_arr == img_idx
        codes_list.append(features.codes[row_mask].toarray().astype(np.float32))
    codes_tensor = torch.from_numpy(np.stack(codes_list)).view(len(image_indices), spatial, spatial, inner_dim)

    meta_lookup = _build_meta_lookup(meta)
    meta_rows = [meta_lookup.get(int(img_idx)) for img_idx in image_indices]
    mask_rgb_list = [
        get_srground_rgb_mask(
            row,
            dataset_root=dataset_root,
            crop_size=crop_size,
        )
        for row in meta_rows
    ]

    matrix_col = features.column_for(int(feature_id))
    if backend == 'plotly':
        from analysis.viz.vis_heatmaps_plotly import build_srground_panel_figure

        figure = build_srground_panel_figure(
            imgs_list,
            codes_tensor,
            matrix_col,
            image_paths,
            mask_rgb_list,
            meta_rows,
            title_feature_id=int(feature_id),
            inner_concepts=inner_dim,
            crop_size=crop_size,
        )
        if show_img:
            figure.show()
            return None
        return figure.to_plotly_json()

    saved = _plot_overlay_and_srground_mask_rows(
        imgs_list,
        codes_tensor,
        matrix_col,
        image_paths,
        mask_rgb_list,
        img_size_inches,
        meta_rows,
        title_feature_id=int(feature_id),
        crop_size=crop_size,
        save_path=None,
        show_img=show_img,
    )
    return saved if isinstance(saved, bytes) else None


def visualize_feature_heatmaps(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    image_indices: List[int],
    image_paths: List[str],
    feature_ids: List[int],
    patches_per_image: Optional[int] = None,
    crop_size: int = 224,
    img_size_inches: float = 4.0,
    show_mask: bool = True,
    save_dir: Optional[str] = None,
    save_ext: str = 'svg',
    file_prefix: str = '',
    show_img: bool = True,
    dataset_root: Optional[str] = None,
    dataset: Optional[str] = None,
    backend: HeatmapBackend = 'matplotlib',
    plotly_layout: HeatmapPlotlyLayout = 'grid',
) -> List[Dict[str, object]]:
    """
    Визуализирует тепловые карты SAE-признаков из предвычисленных sparse активаций.

    Для каждого feature_id отображается:
    - overlay-хитмап поверх искажённого изображения
    - (опционально) вторая строка: GT-маска (QGround/SRGround) или |distorted − original|

    Параметры
    ----------
    meta             : DataFrame с метаданными (image_idx, patch_idx, ...)
    features         : CSR activations with global id per column
    image_indices    : индексы изображений (image_idx) для визуализации
    image_paths      : пути к соответствующим PNG-файлам
    feature_ids      : global SAE feature ids to visualize
    patches_per_image: число патчей на изображение; если None — из patch_idx
    crop_size        : размер кропа при кэшировании
    img_size_inches  : размер одного изображения на фигуре (в дюймах)
    show_mask        : вторая строка — GT-маска или |distorted − original|, если маски нет
    save_dir         : директория для сохранения PNG; если None — PNG в памяти (ключ ``bytes``)
    file_prefix      : префикс имени файла (например, stage/agg)
    show_img         : показывать ли фигуры inline

    Возвращает
    ----------
    List[Dict[str, object]] — артефакты с ключом ``path`` (диск) или ``bytes`` (память)
    """
    assert len(image_indices) == len(image_paths), \
        "image_indices и image_paths должны иметь одинаковую длину"

    codes = features.codes
    inner_dim = codes.shape[1]

    if patches_per_image is None:
        patches_per_image = int(meta['patch_idx'].max()) + 1

    spatial = int(math.isqrt(patches_per_image))
    assert spatial * spatial == patches_per_image, (
        f"Число патчей {patches_per_image} не является точным квадратом — "
        f"проверьте crop_size или слой модели"
    )

    preprocess = transforms.Compose(
        [
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
        ]
    )

    pil_images = [Image.open(p).convert("RGB") for p in image_paths]
    return visualize_feature_heatmaps_from_images(
        meta=meta,
        features=features,
        image_indices=image_indices,
        images=pil_images,
        image_names=image_paths,
        feature_ids=feature_ids,
        patches_per_image=patches_per_image,
        crop_size=crop_size,
        img_size_inches=img_size_inches,
        show_mask=show_mask,
        save_dir=save_dir,
        save_ext=save_ext,
        file_prefix=file_prefix,
        show_img=show_img,
        preprocess=preprocess,
        dataset_root=dataset_root,
        dataset=dataset,
        backend=backend,
        plotly_layout=plotly_layout,
    )


def visualize_feature_heatmaps_from_images(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    image_indices: List[int],
    images: List[Image.Image],
    image_names: List[str],
    feature_ids: List[int],
    patches_per_image: Optional[int] = None,
    crop_size: int = 224,
    img_size_inches: float = 4.0,
    show_mask: bool = True,
    save_dir: Optional[str] = None,
    save_ext: str = 'svg',
    file_prefix: str = '',
    show_img: bool = True,
    preprocess: Optional[object] = None,
    dataset_root: Optional[str] = None,
    dataset: Optional[str] = None,
    backend: HeatmapBackend = 'matplotlib',
    plotly_layout: HeatmapPlotlyLayout = 'grid',
) -> List[Dict[str, str]]:
    assert len(image_indices) == len(images) == len(image_names), (
        "image_indices, images, and image_names must have the same length"
    )

    batch = _prepare_heatmap_batch(
        meta,
        features,
        image_indices,
        images,
        image_names,
        patches_per_image=patches_per_image,
        crop_size=crop_size,
        show_mask=show_mask,
        preprocess=preprocess,
        dataset_root=dataset_root,
        dataset=dataset,
    )

    save_root = Path(save_dir) if save_dir is not None else None
    if save_root is not None and not save_root.exists():
        save_root.mkdir(parents=True, exist_ok=True)
    artifacts: List[Dict[str, object]] = []

    for global_feature_id in feature_ids:
        matrix_col = features.column_for(int(global_feature_id))
        if backend == 'plotly':
            if plotly_layout == 'compact':
                from analysis.viz.vis_heatmaps_plotly import build_compact_overlay_figure

                figure = build_compact_overlay_figure(
                    batch.imgs_list[0],
                    batch.codes_tensor[0],
                    matrix_col,
                    title_feature_id=int(global_feature_id),
                    inner_concepts=batch.inner_dim,
                )
            else:
                from analysis.viz.vis_heatmaps_plotly import build_overlay_grid_figure

                figure = build_overlay_grid_figure(
                    batch.imgs_list,
                    batch.codes_tensor,
                    matrix_col,
                    batch.image_names,
                    batch.meta_rows,
                    title_feature_id=int(global_feature_id),
                    inner_concepts=batch.inner_dim,
                )
            if show_img:
                figure.show()
            else:
                _append_plotly_artifact(
                    artifacts,
                    kind='overlay',
                    feature_id=int(global_feature_id),
                    figure_json=figure.to_plotly_json(),
                )
            continue

        safe_prefix = f'{file_prefix}_' if file_prefix else ''
        overlay_name = f'{safe_prefix}feature_{global_feature_id}_overlay.{save_ext}'
        overlay_path = str(save_root / overlay_name) if save_root is not None else None
        saved_overlay = _plot_heatmap_grid(
            batch.imgs_list,
            batch.codes_tensor,
            matrix_col,
            batch.image_names,
            img_size_inches,
            meta_rows=batch.meta_rows,
            save_path=overlay_path,
            save_ext=save_ext,
            show_img=show_img,
            title_feature_id=int(global_feature_id),
        )
        _append_heatmap_artifact(
            artifacts,
            kind='overlay',
            feature_id=int(global_feature_id),
            saved=saved_overlay,
        )
        if show_mask and batch.has_annotation_masks:
            mask_name = f'{safe_prefix}feature_{global_feature_id}_mask.{save_ext}'
            mask_save_path = str(save_root / mask_name) if save_root is not None else None
            saved_mask = _plot_annotation_mask_grid(
                batch.mask_rgb_list,
                global_feature_id,
                batch.image_names,
                dataset=str(batch.mask_dataset or 'QGround'),
                crop_size=crop_size,
                meta_rows=batch.meta_rows,
                img_size_inches=img_size_inches,
                save_path=mask_save_path,
                show_img=show_img,
            )
            _append_heatmap_artifact(
                artifacts,
                kind='mask',
                feature_id=int(global_feature_id),
                saved=saved_mask,
            )
        elif show_mask and any(t is not None for t in batch.orig_tensors):
            diff_name = f'{safe_prefix}feature_{global_feature_id}_diff.{save_ext}'
            diff_path = str(save_root / diff_name) if save_root is not None else None
            saved_diff = _plot_diff_grid(
                batch.imgs_list,
                batch.orig_tensors,
                global_feature_id,
                batch.image_names,
                img_size_inches,
                meta_rows=batch.meta_rows,
                save_path=diff_path,
                show_img=show_img,
            )
            _append_heatmap_artifact(
                artifacts,
                kind='diff',
                feature_id=int(global_feature_id),
                saved=saved_diff,
            )

    return artifacts