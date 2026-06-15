"""
Scatter-plot активаций SAE-признаков, часть функций тоже из PatchSAE:
log(sparsity) × log(mean_acts), окрашенные по энтропии меток искажений.
"""

from pathlib import Path

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import plotly.express as px

from analysis.features.feature_indexing import FeatureMatrix
from analysis.metrics.iou_utils import compute_iou_per_feature
from analysis.metrics.precision_recall import compute_distortion_precision, compute_distortion_recall
from analysis.metrics.roc_auc import compute_distortion_roc_auc

def calculate_entropy(
    top_val: torch.Tensor,
    top_label: torch.Tensor,
    ignore_label_idx: Optional[int] = None,
    eps: float = 1e-9,
) -> torch.Tensor:
    dict_size = top_label.shape[0]
    entropy = torch.zeros(dict_size)

    for i in range(dict_size):
        unique_labels, counts = top_label[i].unique(return_counts=True)
        if ignore_label_idx is not None:
            mask = unique_labels != ignore_label_idx
            counts = counts[mask]
            unique_labels = unique_labels[mask]

        if len(unique_labels) == 0 or counts.sum().item() < 10:
            entropy[i] = -1
            continue

        summed_probs = torch.zeros(len(unique_labels), dtype=top_val.dtype)
        for j, label in enumerate(unique_labels):
            summed_probs[j] = top_val[i][top_label[i] == label].sum().item()

        summed_probs = summed_probs / summed_probs.sum()
        entropy[i] = -torch.sum(summed_probs * torch.log(summed_probs + eps))

    return entropy


def get_top_k_patches(
    codes: sp.csr_matrix,
    meta: pd.DataFrame,
    top_k: Optional[int] = 50,
    label_col: str = 'dist_group',
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """
    Для каждого признака SAE выбирает top-K патчей с наибольшими активациями.

    Параметры
    ----------
    codes     : CSR матрица (n_patches, n_features)
    meta      : DataFrame с колонкой label_col
    top_k     : число патчей; None — все ненулевые (с паддингом до max nnz)
    label_col : 'dist_group' или 'dist_type'

    Возвращает
    ----------
    top_val     : FloatTensor (n_features, effective_k)
    top_label   : LongTensor  (n_features, effective_k)
    label_names : List[str] — расшифровка числовых меток
    """
    n_patches, n_features = codes.shape

    raw_labels = meta[label_col].values
    label_names, label_int = np.unique(raw_labels, return_inverse=True)
    label_int = torch.from_numpy(label_int.astype(np.int64))

    codes_csc = codes.tocsc()

    if top_k is None:
        nnz_per_feat = np.diff(codes_csc.indptr)
        effective_k = int(nnz_per_feat.max()) if codes_csc.nnz > 0 else 1
    else:
        effective_k = min(top_k, n_patches)

    top_val = torch.zeros(n_features, effective_k, dtype=torch.float32)
    top_label = torch.zeros(n_features, effective_k, dtype=torch.long)

    for feat_idx in range(n_features):
        col = codes_csc.getcol(feat_idx)
        col_data = col.data
        col_rows = col.indices

        if len(col_data) == 0:
            continue

        if top_k is None:
            k = len(col_data)
            order = np.argsort(col_data)[::-1]
        else:
            k = min(effective_k, len(col_data))
            order = np.argpartition(col_data, -k)[-k:]
            order = order[np.argsort(col_data[order])[::-1]]

        top_val[feat_idx, :k] = torch.from_numpy(col_data[order[:k]].astype(np.float32))
        top_label[feat_idx, :k] = label_int[col_rows[order[:k]]]

    return top_val, top_label, list(label_names)


def prepare_scatter_stats(
    codes: sp.csr_matrix,
    meta: pd.DataFrame,
    top_k: Optional[int] = 50,
    label_col: str = 'dist_group',
    group_filter: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """
    Собирает словарь статистик, совместимый с get_stats_scatter_plot.

    Параметры
    ----------
    codes        : CSR матрица (n_patches, n_features)
    meta         : DataFrame с метаданными
    top_k        : число top-патчей для расчёта энтропии
    label_col    : 'dist_group' или 'dist_type'
    group_filter : если задана — фильтрует строки по dist_group == group_filter

    Возвращает
    ----------
    stats       : dict с ключами 'sparsity', 'mean_acts', 'top_entropy' — FloatTensors
    label_names : List[str]
    """
    if group_filter is not None:
        row_mask = (meta['dist_group'] == group_filter).values
        codes = codes[row_mask]
        meta = meta[row_mask].reset_index(drop=True)

    codes_f32 = codes.astype(np.float32)
    sparsity = torch.from_numpy(np.asarray((codes_f32 > 0).mean(axis=0)).ravel())
    mean_acts = torch.from_numpy(np.asarray(codes_f32.mean(axis=0)).ravel())

    top_val, top_label, label_names = get_top_k_patches(codes, meta, top_k=top_k, label_col=label_col)
    top_entropy = calculate_entropy(top_val, top_label)

    stats = {
        'sparsity': sparsity.float(),
        'mean_acts': mean_acts.float(),
        'top_entropy': top_entropy.float(),
    }
    return stats, label_names


def _metric_df_to_feature_vector(
    metric_df: pd.DataFrame,
    features: FeatureMatrix,
    category_aggregation: str = 'max',
) -> np.ndarray:
    n_features = features.n_features
    metric_values = np.full((n_features,), np.nan, dtype=np.float32)
    if metric_df.empty:
        return metric_values
    category_aggregation = str(category_aggregation).strip().lower()
    if category_aggregation not in {'max', 'mean'}:
        raise ValueError(f"Unsupported category aggregation: {category_aggregation!r}. Allowed: ('max', 'mean')")
    global_to_col = {int(gid): col for col, gid in enumerate(features.column_feature_ids)}
    numeric_df = metric_df.apply(pd.to_numeric, errors='coerce')
    for column in numeric_df.columns:
        try:
            global_id = int(column)
        except (TypeError, ValueError):
            continue
        col = global_to_col.get(global_id)
        if col is None:
            continue
        column_values = numeric_df[column].to_numpy(dtype=np.float32)
        finite_values = column_values[np.isfinite(column_values)]
        if finite_values.size == 0:
            continue
        if category_aggregation == 'max':
            aggregated_value = float(np.max(finite_values))
        else:
            aggregated_value = float(np.mean(finite_values))
        metric_values[col] = aggregated_value
    return metric_values


def _compute_color_metric_values(color_metric: str,
                                 features: FeatureMatrix,
                                 meta: pd.DataFrame,
                                 label_col: str,
                                 stats: Dict[str, torch.Tensor],
                                 category_aggregation: str = 'max',
                                 activation_threshold: float = 0.0,
                                 cache_path: Optional[str] = None,
                                 *,
                                 dataset: str) -> torch.Tensor:
    '''
    Вычисляет вектор значений метрики для окрашивания точек на scatter plot.
    Поддерживает 'entropy', 'roc_auc', 'iou', 'precision' и 'recall'.
    Для табличных метрик возвращает вектор длины n_features,
    агрегируя значения по категориям из label_col.
    '''
    color_metric = str(color_metric).strip().lower()
    if color_metric == 'entropy':
        return stats['top_entropy']
    if color_metric == 'roc_auc':
        auc_df = compute_distortion_roc_auc(
            meta=meta,
            features=features,
            group_col=label_col,
            level='patch',
            cache_path=cache_path,
        )
        metric_values = _metric_df_to_feature_vector(
            metric_df=auc_df,
            features=features,
            category_aggregation=category_aggregation,
        )
        return torch.from_numpy(metric_values).float()
    if color_metric == 'iou':
        spatial_shape = 1, meta.groupby('image_idx').size().max()
        iou_df = compute_iou_per_feature(
            features=features,
            meta_df=meta,
            spatial_shape=spatial_shape,
            group_col=label_col,
            cache_path=cache_path,
            dataset=dataset,
        )
        metric_values = _metric_df_to_feature_vector(
            metric_df=iou_df,
            features=features,
            category_aggregation=category_aggregation,
        )
        return torch.from_numpy(metric_values).float()
    if color_metric == 'precision':
        precision_df = compute_distortion_precision(
            meta=meta,
            features=features,
            group_col=label_col,
            level='patch',
            activation_threshold=activation_threshold,
            cache_path=cache_path,
        )
        metric_values = _metric_df_to_feature_vector(
            metric_df=precision_df,
            features=features,
            category_aggregation=category_aggregation,
        )
        return torch.from_numpy(metric_values).float()
    if color_metric == 'recall':
        recall_df = compute_distortion_recall(
            meta=meta,
            features=features,
            group_col=label_col,
            level='patch',
            activation_threshold=activation_threshold,
            cache_path=cache_path,
        )
        metric_values = _metric_df_to_feature_vector(
            metric_df=recall_df,
            features=features,
            category_aggregation=category_aggregation,
        )
        return torch.from_numpy(metric_values).float()
    raise ValueError(
        f"Unsupported scatter color metric: {color_metric!r}. Allowed: ('entropy', 'iou', 'roc_auc', 'precision', 'recall')"
    )


# ---------------------------------------------------------------------------
# Scatter plot
# ---------------------------------------------------------------------------


def get_stats_scatter_plot(stats: Dict[str, torch.Tensor], color_metric_values: Optional[torch.Tensor] = None, color_metric_label: str = 'entropy', mask: Optional[torch.Tensor] = None, backend: str = 'plotly', save_directory: Optional[str] = None, file_stem: str = 'scatter_plot', save_html: bool = False, show: bool = True, eps: float = 1e-9, title: Optional[str] = None) -> Dict[str, Optional[str]]:
    if color_metric_values is None:
        color_metric_values = stats['top_entropy']
    if color_metric_values.shape != stats['sparsity'].shape:
        raise ValueError('color_metric_values must match stats feature dimension: {} vs {}'.format(tuple(color_metric_values.shape), tuple(stats['sparsity'].shape)))
    if mask is None:
        mask = torch.ones_like(stats['sparsity'], dtype=torch.bool)
    indices = torch.where(mask)[0]
    plotting_data = torch.stack([torch.log10(stats['sparsity'][mask] + eps), torch.log10(stats['mean_acts'][mask] + eps), color_metric_values[mask], indices.float()], dim=0).T
    x_label = 'log10(sparsity)'
    y_label = 'log10(mean_acts)'
    color_label = str(color_metric_label)
    hover_label = 'index'
    df = pd.DataFrame(plotting_data.numpy(), columns=[x_label, y_label, color_label, hover_label])
    backend = str(backend).lower().strip()
    if backend not in {'plotly', 'matplotlib'}:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib', got {backend!r}")
    saved_png: Optional[str] = None
    saved_html: Optional[str] = None
    saved_svg: Optional[str] = None
    if backend == 'plotly':
        fig = px.scatter(df, x=x_label, y=y_label, color=color_label, marginal_x='histogram', marginal_y='histogram', opacity=0.5, hover_data=[hover_label])
        if title is not None:
            fig.update_layout(title=title)
        if save_directory is not None:
            save_dir = Path(save_directory)
            save_dir.mkdir(parents=True, exist_ok=True)
            png_path = save_dir / f'{file_stem}.png'
            try:
                fig.write_image(png_path)
                saved_png = str(png_path)
            except Exception as exc:
                print(f'[warn] Failed to save Plotly PNG to {png_path}: {exc}')
                print('[warn] Install kaleido to enable Plotly PNG export.')
            if save_html:
                html_path = save_dir / f'{file_stem}.html'
                fig.write_html(html_path, include_plotlyjs='cdn')
                saved_html = str(html_path)
            svg_path = save_dir / f'{file_stem}.svg'
            try:
                fig.write_image(svg_path)
                saved_svg = str(svg_path)
            except Exception as exc:
                print(f'[warn] Failed to save Plotly SVG to {svg_path}: {exc}')
                print('[warn] Install kaleido to enable Plotly SVG export.')
        if show:
            fig.show()
    else:
        fig, ax = plt.subplots(figsize=(10, 7))
        scatter = ax.scatter(df[x_label], df[y_label], c=df[color_label], cmap='viridis', alpha=0.6, s=14, edgecolors='none')
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title or 'Scatter of SAE feature stats')
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label(color_label)
        fig.tight_layout()
        if save_directory is not None:
            save_dir = Path(save_directory)
            save_dir.mkdir(parents=True, exist_ok=True)
            png_path = save_dir / f'{file_stem}.png'
            fig.savefig(png_path, dpi=200, bbox_inches='tight')
            saved_png = str(png_path)
            svg_path = save_dir / f'{file_stem}.svg'
            fig.savefig(svg_path, format='svg', bbox_inches='tight')
            saved_svg = str(svg_path)
            if save_html:
                print('[warn] save_html=True ignored for matplotlib backend.')
        if show:
            plt.show()
        else:
            plt.close(fig)
    return {'png_path': saved_png, 'html_path': saved_html, 'svg_path': saved_svg}


def scatter_plot_by_distortion(features: FeatureMatrix,
                               meta: pd.DataFrame,
                               mode: str = 'group', 
                               group_name: Optional[str] = None, 
                               top_k: Optional[int] = 50, 
                               color_metric: str = 'entropy', 
                               per_category: bool = True, 
                               activation_threshold: float = 0.0,
                               backend: str = 'plotly', 
                               save_directory: Optional[str] = None, 
                               file_stem: Optional[str] = None, 
                               save_html: bool = False, 
                               show: bool = True,
                               cache_path: Optional[str] = None,
                               *,
                               dataset: str,
                               title: Optional[str] = None) -> Dict[str, Optional[str]]:
    if mode == 'group':
        label_col, group_filter = 'dist_group', None
        title_suffix = 'by distortion group'
    elif mode == 'type_in_group':
        if group_name is None:
            raise ValueError("mode='type_in_group' requires group_name")
        label_col, group_filter = 'dist_type', group_name
        title_suffix = f'by distortion type within "{group_name}"'
    else:
        raise ValueError(f"mode must be 'group' or 'type_in_group', got {mode!r}")

    print(f'Preparing stats ({title_suffix})...')
    codes = features.codes
    stats, label_names = prepare_scatter_stats(codes, meta, top_k=top_k, label_col=label_col, group_filter=group_filter)

    if group_filter is None:
        features_slice = features
        meta_slice = meta
    else:
        row_mask = (meta['dist_group'] == group_filter).values
        features_slice = features.with_row_mask(row_mask)
        meta_slice = meta[row_mask].reset_index(drop=True)

    print(f'  Labels ({len(label_names)}): {label_names}')
    print(f'  Features: {stats["sparsity"].shape[0]}')
    print(f'  Color metric: {str(color_metric).lower()} (per_category={per_category})')

    if file_stem is None:
        if mode == 'type_in_group' and group_name is not None:
            normalized_group = group_name.lower().replace(' ', '_')
            file_stem = f'scatter_{mode}_{normalized_group}'
        else:
            file_stem = f'scatter_{mode}'

    plot_title = title
    if plot_title is None:
        plot_title = f'Scatter of SAE feature stats ({title_suffix})'

    metric_name = str(color_metric).strip().lower()

    # Per-category plotting for table metrics
    global_to_col = {
        int(gid): col for col, gid in enumerate(features.column_feature_ids)
    }

    if per_category and metric_name in {'roc_auc', 'iou', 'precision', 'recall'}:
        if metric_name == 'roc_auc':
            metric_df = compute_distortion_roc_auc(
                meta=meta_slice,
                features=features_slice,
                group_col=label_col,
                level='patch',
                cache_path=cache_path,
            )
        elif metric_name == 'iou':
            spatial_shape = 1, meta_slice.groupby('image_idx').size().max()
            metric_df = compute_iou_per_feature(
                features=features_slice,
                meta_df=meta_slice,
                spatial_shape=spatial_shape,
                group_col=label_col,
                cache_path=cache_path,
                dataset=dataset,
            )
        elif metric_name == 'precision':
            metric_df = compute_distortion_precision(
                meta=meta_slice,
                features=features_slice,
                group_col=label_col,
                level='patch',
                activation_threshold=activation_threshold,
                cache_path=cache_path,
            )
        else:
            metric_df = compute_distortion_recall(
                meta=meta_slice,
                features=features_slice,
                group_col=label_col,
                level='patch',
                activation_threshold=activation_threshold,
                cache_path=cache_path,
            )

        results = {'png_path': None, 'html_path': None, 'svg_path': None}
        n_cols = features.n_features
        for category in metric_df.index.tolist():
            row = metric_df.loc[category]
            metric_values = np.full((n_cols,), np.nan, dtype=np.float32)
            for col_name in metric_df.columns:
                try:
                    global_id = int(col_name)
                except Exception:
                    continue
                matrix_col = global_to_col.get(global_id)
                if matrix_col is None:
                    continue
                val = row[col_name]
                metric_values[matrix_col] = np.nan if pd.isna(val) else float(val)

            color_tensor = torch.from_numpy(metric_values).float()
            category_label = str(category)
            cat_file_stem = f"{file_stem}_{category_label}" if file_stem is not None else f"scatter_{metric_name}_{category_label}"

            out = get_stats_scatter_plot(stats, color_metric_values=color_tensor, color_metric_label=f"{metric_name}:{category_label}", mask=None, backend=backend, save_directory=save_directory, file_stem=cat_file_stem, save_html=save_html, show=show, title=f'{plot_title} | {category_label}')
            if out.get('png_path'):
                results['png_path'] = out['png_path']
            if out.get('html_path'):
                results['html_path'] = out['html_path']
            if out.get('svg_path'):
                results['svg_path'] = out['svg_path']

        return results

    # Default single-color-metric path
    color_metric_values = _compute_color_metric_values(
        color_metric=color_metric,
        features=features_slice,
        meta=meta_slice,
        label_col=label_col,
        stats=stats,
        activation_threshold=activation_threshold,
        cache_path=cache_path,
        dataset=dataset,
    )

    category_label = 'all' if metric_name == 'entropy' else label_col
    return get_stats_scatter_plot(stats, color_metric_values=color_metric_values, color_metric_label=str(color_metric).lower(), mask=None, backend=backend, save_directory=save_directory, file_stem=file_stem, save_html=save_html, show=show, title=f'{plot_title} | {category_label}')

