"""Plotly rendering for SAE feature heatmap overlays (dashboard)."""

from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from matplotlib.colors import Colormap
from plotly.subplots import make_subplots

# Keep Dash payloads small: full-res go.Image JSON is multi-MB and very slow to render.
DASHBOARD_DISPLAY_MAX_SIZE = 200
FEATURE_MAP_DISPLAY_MAX_SIZE = 720

from analysis.datasets import SRGROUND_LEGEND_LABELS
from analysis.viz.vis_heatmaps import (
    MASK_LEGEND_FONTSIZE,
    MASK_LEGEND_HANDLE_HEIGHT,
    MASK_LEGEND_HANDLE_LENGTH,
    SHOW_HEATMAP_OVERLAY_LABEL,
    _build_image_title,
    srground_legend_handles,
)

TOGGLE_HEATMAP_OVERLAY_CLIENTSIDE = """
function(showValue, figure) {
    if (!figure || !figure.data) {
        return window.dash_clientside.no_update;
    }
    const show = Array.isArray(showValue) && showValue.indexOf("show") !== -1;
    let changed = false;
    for (let i = 0; i < figure.data.length; i++) {
        const trace = figure.data[i];
        if (trace.type === "heatmap" && trace.visible !== show) {
            changed = true;
            break;
        }
    }
    if (!changed) {
        return window.dash_clientside.no_update;
    }
    const updated = JSON.parse(JSON.stringify(figure));
    updated.data.forEach(function(trace) {
        if (trace.type === "heatmap") {
            trace.visible = show;
        }
    });
    return updated;
}
"""


def heatmap_overlay_checklist_props() -> dict:
    """Shared Dash Checklist props for the heatmap overlay toggle."""
    return {
        "options": [{"label": SHOW_HEATMAP_OVERLAY_LABEL, "value": "show"}],
        "value": ["show"],
        "className": "feature-heatmap-toggle",
        "inputClassName": "feature-heatmap-toggle-input",
        "labelClassName": "feature-heatmap-toggle-label",
        "inputStyle": {
            "marginRight": f"{max(8, int(round(MASK_LEGEND_HANDLE_LENGTH * 6)))}px",
            "cursor": "pointer",
        },
        "labelStyle": {
            "fontSize": f"{MASK_LEGEND_FONTSIZE}px",
            "display": "inline-flex",
            "alignItems": "center",
            "cursor": "pointer",
            "userSelect": "none",
        },
    }


def _plotly_legend_marker_size() -> int:
    return max(8, int(round(MASK_LEGEND_FONTSIZE * MASK_LEGEND_HANDLE_HEIGHT)))


def _plotly_legend_bottom_margin() -> int:
    return int(24 + MASK_LEGEND_FONTSIZE * 4 + MASK_LEGEND_HANDLE_HEIGHT * 10)
from overcomplete.visualization.cmaps import TAB10_ALPHA, VIRIDIS_ALPHA
from overcomplete.visualization.plot_utils import (
    get_image_dimensions,
    interpolate_cv2,
    normalize,
    np_channel_last,
)


def matplotlib_cmap_to_plotly_colorscale(cmap: Colormap, n: int = 256) -> list[list]:
    """Convert a matplotlib colormap (with alpha) to a Plotly colorscale."""
    colors: list[list] = []
    for i in range(n):
        t = i / max(n - 1, 1)
        rgba = cmap(t)
        colors.append(
            [
                t,
                (
                    f'rgba({int(rgba[0] * 255)},{int(rgba[1] * 255)},'
                    f'{int(rgba[2] * 255)},{rgba[3]:.4f})'
                ),
            ]
        )
    return colors


def tensor_to_rgb_uint8(img_t: torch.Tensor) -> np.ndarray:
    """Tensor (C, H, W) -> uint8 RGB array (H, W, 3) with overcomplete normalization."""
    arr = np_channel_last(img_t)
    arr = normalize(arr)
    rgb = (arr * 255.0).clip(0, 255).astype(np.uint8)
    if rgb.shape[2] == 1:
        rgb = np.repeat(rgb, 3, axis=2)
    return rgb[:, :, :3]


def select_overlay_cmap(display_id: int, inner_concepts: int) -> Colormap:
    if inner_concepts < 10:
        return TAB10_ALPHA[display_id % len(TAB10_ALPHA)]
    return VIRIDIS_ALPHA


def compute_heatmap_grid(
    code_row: torch.Tensor | np.ndarray,
    feature_col: int,
    img_t: torch.Tensor,
) -> np.ndarray:
    """Interpolate sparse patch activations to image resolution."""
    width, height = get_image_dimensions(img_t)
    heatmap_patch = code_row[:, :, feature_col]
    if isinstance(heatmap_patch, torch.Tensor):
        heatmap_patch = heatmap_patch.numpy()
    return interpolate_cv2(heatmap_patch, (width, height))


def _resize_array(
    arr: np.ndarray,
    new_height: int,
    new_width: int,
) -> np.ndarray:
    if arr.ndim == 2:
        tensor = torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0)
        resized = F.interpolate(
            tensor,
            size=(new_height, new_width),
            mode='bilinear',
            align_corners=False,
        )
        return resized.squeeze(0).squeeze(0).numpy()

    tensor = torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0)
    resized = F.interpolate(
        tensor,
        size=(new_height, new_width),
        mode='bilinear',
        align_corners=False,
    )
    return resized.squeeze(0).permute(1, 2, 0).byte().numpy()


def _resize_array_to_target(
    arr: np.ndarray,
    target_size: int,
) -> tuple[np.ndarray, float]:
    """Resize H×W (or H×W×C) so the longest side equals target_size."""
    if arr.ndim == 2:
        height, width = arr.shape
    else:
        height, width = arr.shape[:2]
    longest = max(height, width)
    if longest == target_size:
        return arr, 1.0

    scale = target_size / float(longest)
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    return _resize_array(arr, new_height, new_width), scale


def _downscale_array(
    arr: np.ndarray,
    max_size: int = DASHBOARD_DISPLAY_MAX_SIZE,
) -> tuple[np.ndarray, float]:
    """Downscale H×W (or H×W×C) array for Dash; returns (array, scale factor)."""
    if arr.ndim == 2:
        height, width = arr.shape
    else:
        height, width = arr.shape[:2]
    longest = max(height, width)
    if longest <= max_size:
        return arr, 1.0

    scale = max_size / float(longest)
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    return _resize_array(arr, new_height, new_width), scale


def _apply_compact_layout(fig: go.Figure, *, width: int, height: int) -> None:
    fig.update_layout(
        width=int(width),
        height=int(height),
        autosize=False,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovermode='closest',
        dragmode=False,
        showlegend=False,
        uirevision='heatmap-compact',
    )
    fig.update_xaxes(visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(visible=False, showgrid=False, zeroline=False)


def _apply_dashboard_layout(
    fig: go.Figure,
    *,
    n_rows: int,
    cell_height: int,
    has_legend: bool = False,
) -> None:
    row_gap = 28 if n_rows > 1 else 0
    legend_bottom = _plotly_legend_bottom_margin() if has_legend else 20
    top_margin = 16
    figure_height = int(n_rows * cell_height + top_margin + row_gap + legend_bottom)
    fig.update_layout(
        template='plotly_white',
        height=figure_height,
        autosize=True,
        margin=dict(l=8, r=8, t=top_margin, b=legend_bottom),
        hovermode='closest',
        dragmode='zoom',
        showlegend=has_legend,
        uirevision='heatmap-panel',
    )
    if has_legend:
        fig.update_layout(
            legend=dict(
                orientation='h',
                yanchor='top',
                y=-0.06,
                xanchor='center',
                x=0.5,
                tracegroupgap=0,
                itemsizing='constant',
                itemclick=False,
                itemdoubleclick=False,
                font=dict(size=MASK_LEGEND_FONTSIZE),
                itemwidth=int(max(30, MASK_LEGEND_HANDLE_LENGTH * MASK_LEGEND_FONTSIZE)),
            ),
        )


def set_heatmap_overlay_visible(figure: dict, visible: bool) -> dict:
    """Toggle heatmap traces in a Plotly figure JSON payload (keep base images)."""
    updated = copy.deepcopy(figure)
    for trace in updated.get('data', []):
        if trace.get('type') == 'heatmap':
            trace['visible'] = bool(visible)
    return updated


def empty_heatmap_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        template='plotly_white',
        autosize=True,
        margin=dict(l=24, r=24, t=48, b=24),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            dict(
                text=message,
                x=0.5,
                y=0.5,
                xref='paper',
                yref='paper',
                showarrow=False,
                font=dict(size=14),
            )
        ],
    )
    return figure


def _subplot_titles(
    image_names: List[str],
    meta_rows: List[Optional[object]],
    *,
    include_distortion_subtitle: bool = True,
) -> List[str]:
    titles: List[str] = []
    for img_path, meta_row in zip(image_names, meta_rows):
        title = _build_image_title(
            img_path,
            meta_row,
            include_distortion_subtitle=include_distortion_subtitle,
        )
        titles.append(title or ' ')
    return titles


def _axis_index(row: int, col: int, n_cols: int) -> int:
    return (row - 1) * n_cols + col


def _configure_image_axes(
    fig: go.Figure,
    row: int,
    col: int,
    height: int,
    width: int,
    n_cols: int,
) -> None:
    axis_idx = _axis_index(row, col, n_cols)
    fig.update_xaxes(
        visible=False,
        range=[0, width],
        fixedrange=False,
        row=row,
        col=col,
    )
    fig.update_yaxes(
        visible=False,
        range=[height, 0],
        scaleanchor=f'x{axis_idx}',
        scaleratio=1,
        fixedrange=False,
        row=row,
        col=col,
    )


def _add_overlay_cell(
    fig: go.Figure,
    *,
    row: int,
    col: int,
    n_cols: int,
    img_t: torch.Tensor,
    code_row: torch.Tensor,
    feature_col: int,
    colorscale: list[list],
) -> None:
    rgb = tensor_to_rgb_uint8(img_t)
    heatmap = compute_heatmap_grid(code_row, feature_col, img_t)
    rgb, _scale = _downscale_array(rgb)
    heatmap, _ = _downscale_array(heatmap)
    height, width = rgb.shape[:2]
    zmax = float(np.max(heatmap)) if np.max(heatmap) > 0 else 1.0

    fig.add_trace(
        go.Image(z=rgb, hoverinfo='skip'),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Heatmap(
            z=heatmap,
            colorscale=colorscale,
            showscale=False,
            hovertemplate='Activation: %{z:.4g}<extra></extra>',
            zmin=0.0,
            zmax=zmax,
        ),
        row=row,
        col=col,
    )
    _configure_image_axes(fig, row, col, height, width, n_cols)


def _add_mask_cell(
    fig: go.Figure,
    *,
    row: int,
    col: int,
    n_cols: int,
    mask_rgb: Optional[np.ndarray],
    crop_size: int,
) -> None:
    axis_idx = _axis_index(row, col, n_cols)
    if mask_rgb is None:
        fig.add_annotation(
            text='annotation mask not found',
            xref=f'x{axis_idx} domain',
            yref=f'y{axis_idx} domain',
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=10),
        )
        fig.update_xaxes(visible=False, row=row, col=col)
        fig.update_yaxes(visible=False, row=row, col=col)
        return

    mask_rgb, scale = _downscale_array(mask_rgb.astype(np.uint8))
    height, width = mask_rgb.shape[:2]
    fig.add_trace(
        go.Image(z=mask_rgb, hoverinfo='skip'),
        row=row,
        col=col,
    )

    rect_size = float(crop_size) * scale
    rect_x = (width - rect_size) / 2.0
    rect_y = (height - rect_size) / 2.0
    fig.add_shape(
        type='rect',
        x0=rect_x,
        y0=rect_y,
        x1=rect_x + rect_size,
        y1=rect_y + rect_size,
        line=dict(color='black', width=2, dash='dash'),
        fillcolor='rgba(0,0,0,0)',
        row=row,
        col=col,
    )
    _configure_image_axes(fig, row, col, height, width, n_cols)


def _add_srground_legend(fig: go.Figure, mask_rgb_list: List[Optional[np.ndarray]]) -> None:
    sr_artifact_label = SRGROUND_LEGEND_LABELS.get('sr_artifact', 'SR artifact')
    handles = srground_legend_handles(mask_rgb_list)
    for handle in handles:
        face = handle.get_facecolor()
        label = handle.get_label()
        if label == sr_artifact_label:
            continue
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode='markers',
                marker=dict(
                    size=_plotly_legend_marker_size(),
                    color=(
                        f'rgba({int(face[0]*255)},{int(face[1]*255)},'
                        f'{int(face[2]*255)},{face[3]:.4f})'
                    ),
                    symbol='square',
                ),
                name=label,
                showlegend=True,
                hoverinfo='skip',
            )
        )


def build_compact_overlay_figure(
    img_t: torch.Tensor,
    code_row: torch.Tensor,
    feature_col: int,
    *,
    title_feature_id: int,
    inner_concepts: int,
    display_max_size: int = FEATURE_MAP_DISPLAY_MAX_SIZE,
) -> go.Figure:
    """Single-image overlay sized to the image — no subplot chrome or white padding."""
    display_id = int(title_feature_id)
    cmap = select_overlay_cmap(display_id, inner_concepts)
    colorscale = matplotlib_cmap_to_plotly_colorscale(cmap)

    rgb = tensor_to_rgb_uint8(img_t)
    heatmap = compute_heatmap_grid(code_row, feature_col, img_t)
    rgb, _scale = _resize_array_to_target(rgb, display_max_size)
    heatmap, _ = _resize_array_to_target(heatmap, display_max_size)
    height, width = rgb.shape[:2]
    zmax = float(np.max(heatmap)) if np.max(heatmap) > 0 else 1.0

    fig = go.Figure()
    fig.add_trace(go.Image(z=rgb, hoverinfo='skip'))
    fig.add_trace(
        go.Heatmap(
            z=heatmap,
            colorscale=colorscale,
            showscale=False,
            hovertemplate='Activation: %{z:.4g}<extra></extra>',
            zmin=0.0,
            zmax=zmax,
        ),
    )
    fig.update_xaxes(visible=False, range=[0, width], fixedrange=True)
    fig.update_yaxes(
        visible=False,
        range=[height, 0],
        scaleanchor='x',
        scaleratio=1,
        fixedrange=True,
    )
    _apply_compact_layout(fig, width=width, height=height)
    return fig


def build_overlay_grid_figure(
    imgs_list: List[torch.Tensor],
    codes_tensor: torch.Tensor,
    feature_col: int,
    image_names: List[str],
    meta_rows: Optional[List[Optional[object]]] = None,
    *,
    title_feature_id: int,
    inner_concepts: int,
    include_distortion_subtitle: bool = True,
) -> go.Figure:
    """Single-row grid of SAE heatmap overlays."""
    batch_size = len(imgs_list)
    if meta_rows is None:
        meta_rows = [None] * batch_size

    display_id = int(title_feature_id)
    cmap = select_overlay_cmap(display_id, inner_concepts)
    colorscale = matplotlib_cmap_to_plotly_colorscale(cmap)

    fig = make_subplots(
        rows=1,
        cols=batch_size,
        subplot_titles=_subplot_titles(
            image_names,
            meta_rows,
            include_distortion_subtitle=include_distortion_subtitle,
        ),
        horizontal_spacing=0.02,
    )

    for col_idx, (img_t, code_row, img_path, meta_row) in enumerate(
        zip(imgs_list, codes_tensor, image_names, meta_rows),
        start=1,
    ):
        _add_overlay_cell(
            fig,
            row=1,
            col=col_idx,
            n_cols=batch_size,
            img_t=img_t,
            code_row=code_row,
            feature_col=feature_col,
            colorscale=colorscale,
        )

    _apply_dashboard_layout(
        fig,
        n_rows=1,
        cell_height=DASHBOARD_DISPLAY_MAX_SIZE,
        has_legend=False,
    )
    return fig


def build_srground_panel_figure(
    imgs_list: List[torch.Tensor],
    codes_tensor: torch.Tensor,
    feature_col: int,
    image_names: List[str],
    mask_rgb_list: List[Optional[np.ndarray]],
    meta_rows: Optional[List[Optional[object]]] = None,
    *,
    title_feature_id: int,
    inner_concepts: int,
    crop_size: int,
) -> go.Figure:
    """Two-row panel: SAE overlays + SRGround GT masks with legend."""
    batch_size = len(imgs_list)
    if meta_rows is None:
        meta_rows = [None] * batch_size

    display_id = int(title_feature_id)
    cmap = select_overlay_cmap(display_id, inner_concepts)
    colorscale = matplotlib_cmap_to_plotly_colorscale(cmap)

    fig = make_subplots(
        rows=2,
        cols=batch_size,
        subplot_titles=_subplot_titles(
            image_names,
            meta_rows,
            include_distortion_subtitle=False,
        ),
        horizontal_spacing=0.02,
        vertical_spacing=0.06,
        row_heights=[0.55, 0.45],
    )

    for col_idx, (img_t, code_row) in enumerate(zip(imgs_list, codes_tensor), start=1):
        _add_overlay_cell(
            fig,
            row=1,
            col=col_idx,
            n_cols=batch_size,
            img_t=img_t,
            code_row=code_row,
            feature_col=feature_col,
            colorscale=colorscale,
        )

    for col_idx, mask_rgb in enumerate(mask_rgb_list, start=1):
        _add_mask_cell(
            fig,
            row=2,
            col=col_idx,
            n_cols=batch_size,
            mask_rgb=mask_rgb,
            crop_size=crop_size,
        )

    _add_srground_legend(fig, mask_rgb_list)

    _apply_dashboard_layout(
        fig,
        n_rows=2,
        cell_height=DASHBOARD_DISPLAY_MAX_SIZE,
        has_legend=True,
    )
    return fig
