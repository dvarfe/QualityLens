"""Precision/Recall computations for SAE feature analysis."""

from typing import List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm import tqdm

from analysis.cache_utils import load_parquet_cache, save_parquet_cache
from analysis.features.feature_indexing import FeatureMatrix
from analysis.metrics.correlations import _prepare_codes_and_categories


def _compute_binary_metric_chunk(
    scores: np.ndarray,
    positives_mask: np.ndarray,
    metric_name: str,
    activation_threshold: float,
) -> np.ndarray:
    """Compute precision/recall for a block of features."""
    preds = scores > float(activation_threshold)
    positives_col = positives_mask[:, None]

    tp = np.logical_and(preds, positives_col).sum(axis=0).astype(np.float32)
    pred_pos = preds.sum(axis=0).astype(np.float32)
    true_pos_total = float(positives_mask.sum())

    if metric_name == 'precision':
        out = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    elif metric_name == 'recall':
        if true_pos_total <= 0:
            out = np.zeros_like(tp)
        else:
            out = tp / true_pos_total
    else:
        raise ValueError(f"Unsupported metric_name={metric_name!r}. Allowed: ('precision', 'recall')")

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _compute_distortion_binary_metric(
    metric_name: str,
    meta: pd.DataFrame,
    features: FeatureMatrix,
    group_col: str = 'dist_type',
    *,
    global_feature_ids: Optional[List[int]] = None,
    level: str = 'image',
    feature_chunk_size: int = 512,
    activation_threshold: float = 0.0,
    show_progress_bars: bool = True,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    cache_label = metric_name
    cached = load_parquet_cache(cache_path, label=cache_label)
    if cached is not None:
        return cached

    work_features = features.subset(global_feature_ids)
    work_codes, _, feature_names, unique_categories, cat_idx = _prepare_codes_and_categories(
        meta=meta,
        features=work_features,
        group_col=group_col,
        level=level,
        binarize=False,
    )

    _n_samples, n_features = work_codes.shape
    n_cats = len(unique_categories)

    if feature_chunk_size <= 0:
        raise ValueError(f'feature_chunk_size must be > 0, got {feature_chunk_size}')

    metric_mat = np.empty((n_cats, n_features), dtype=np.float32)

    for start in tqdm(
        range(0, n_features, feature_chunk_size),
        desc=f'Computing {metric_name}',
        unit='chunk',
        disable=not show_progress_bars,
    ):
        end = min(start + feature_chunk_size, n_features)
        if sp.issparse(work_codes):
            x_values = work_codes[:, start:end].toarray().astype(np.float32, copy=False)
        else:
            x_values = np.asarray(work_codes[:, start:end], dtype=np.float32)

        for cat_i in range(n_cats):
            positives_mask = cat_idx == cat_i
            metric_mat[cat_i, start:end] = _compute_binary_metric_chunk(
                scores=x_values,
                positives_mask=positives_mask,
                metric_name=metric_name,
                activation_threshold=activation_threshold,
            )

    result = pd.DataFrame(metric_mat, index=unique_categories, columns=feature_names)
    save_parquet_cache(result, cache_path, label=cache_label)
    return result


def compute_distortion_precision(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    group_col: str = 'dist_type',
    *,
    global_feature_ids: Optional[List[int]] = None,
    level: str = 'image',
    feature_chunk_size: int = 512,
    activation_threshold: float = 0.0,
    show_progress_bars: bool = True,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """Compute one-vs-rest precision for distortion categories by feature."""
    return _compute_distortion_binary_metric(
        metric_name='precision',
        meta=meta,
        features=features,
        group_col=group_col,
        global_feature_ids=global_feature_ids,
        level=level,
        feature_chunk_size=feature_chunk_size,
        activation_threshold=activation_threshold,
        show_progress_bars=show_progress_bars,
        cache_path=cache_path,
    )


def compute_distortion_recall(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    group_col: str = 'dist_type',
    *,
    global_feature_ids: Optional[List[int]] = None,
    level: str = 'image',
    feature_chunk_size: int = 512,
    activation_threshold: float = 0.0,
    show_progress_bars: bool = True,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """Compute one-vs-rest recall for distortion categories by feature."""
    return _compute_distortion_binary_metric(
        metric_name='recall',
        meta=meta,
        features=features,
        group_col=group_col,
        global_feature_ids=global_feature_ids,
        level=level,
        feature_chunk_size=feature_chunk_size,
        activation_threshold=activation_threshold,
        show_progress_bars=show_progress_bars,
        cache_path=cache_path,
    )
