"""Mutual information computations for SAE feature analysis."""

from typing import List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm import tqdm

from analysis.cache_utils import load_parquet_cache, save_parquet_cache
from analysis.features.feature_indexing import FeatureMatrix
from analysis.metrics.correlations import _prepare_codes_and_categories


def _build_contingency_bincount(
    x_bin: np.ndarray,
    cat_idx: np.ndarray,
    n_cats: int,
    n_bins: int,
) -> np.ndarray:
    """Build contingency[c, b, f] counts using a fast bincount kernel."""
    n_samples, n_features = x_bin.shape
    if cat_idx.shape[0] != n_samples:
        raise ValueError('cat_idx length must match number of samples in x_bin')

    contingency = np.empty((n_cats, n_bins, n_features), dtype=np.float64)
    packed_base = cat_idx.astype(np.int32, copy=False) * n_bins

    for fid in range(n_features):
        packed = packed_base + x_bin[:, fid]
        counts = np.bincount(packed, minlength=n_cats * n_bins)
        contingency[:, :, fid] = counts.reshape(n_cats, n_bins)

    return contingency


def compute_distortion_mutual_information(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    group_col: str = 'dist_group',
    *,
    global_feature_ids: Optional[List[int]] = None,
    binarize: bool = False,
    level: str = 'image',
    n_bins: int = 16,
    feature_chunk_size: int = 512,
    show_progress_bars: bool = True,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute mutual information between SAE feature activations and
    a binary indicator for each distortion category.

    Returns a DataFrame of shape (n_categories x n_features), values >= 0.

    The computation is chunked over features to keep memory bounded.
    """
    cached = load_parquet_cache(cache_path, label='mutual information')
    if cached is not None:
        return cached

    work_features = features.subset(global_feature_ids)

    work_codes, _, feature_names, unique_categories, cat_idx = _prepare_codes_and_categories(
        meta=meta,
        features=work_features,
        group_col=group_col,
        level=level,
        binarize=binarize,
    )

    _, n_features = work_codes.shape
    n_cats = len(unique_categories)

    if feature_chunk_size <= 0:
        raise ValueError(f'feature_chunk_size must be > 0, got {feature_chunk_size}')

    quantiles = np.linspace(0, 1, n_bins + 1)
    mi_mat = np.empty((n_cats, n_features), dtype=np.float32)

    for start in tqdm(range(0, n_features, feature_chunk_size), desc='Computing MI', unit='chunk', disable=not show_progress_bars):
        end = min(start + feature_chunk_size, n_features)
        if sp.issparse(work_codes):
            x_values = work_codes[:, start:end].toarray().astype(np.float32, copy=False)
        else:
            x_values = np.asarray(work_codes[:, start:end], dtype=np.float32)

        edges = np.quantile(x_values, quantiles, axis=0)
        x_bin = np.zeros_like(x_values, dtype=np.int16)
        for b in range(n_bins - 1):
            x_bin += (x_values > edges[b + 1]).astype(np.int16)

        contingency = _build_contingency_bincount(
            x_bin=x_bin,
            cat_idx=cat_idx,
            n_cats=n_cats,
            n_bins=n_bins,
        )

        total = contingency.sum(axis=1, keepdims=True)
        pxy = contingency / total.clip(min=1e-12)
        px = pxy.sum(axis=0, keepdims=True)
        py = pxy.sum(axis=1, keepdims=True)

        with np.errstate(divide='ignore', invalid='ignore'):
            log_ratio = np.where(pxy > 0, np.log(pxy / (py * px).clip(min=1e-12)), 0.0)

        mi_chunk = (pxy * log_ratio).sum(axis=1)
        mi_mat[:, start:end] = mi_chunk.astype(np.float32)

    result = pd.DataFrame(mi_mat, index=unique_categories, columns=feature_names)

    save_parquet_cache(result, cache_path, label='mutual information')

    return result
