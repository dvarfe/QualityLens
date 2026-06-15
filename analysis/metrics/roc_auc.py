"""ROC-AUC computations for SAE feature analysis."""

from typing import List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from tqdm import tqdm

from analysis.cache_utils import load_parquet_cache, save_parquet_cache
from analysis.features.feature_indexing import FeatureMatrix
from analysis.metrics.correlations import _prepare_codes_and_categories


def _auc_from_scores(scores: np.ndarray, positives_mask: np.ndarray) -> float:
    """Compute binary ROC-AUC via rank statistics with neutral fallback for degenerate labels."""
    n_pos = int(positives_mask.sum())
    n_total = int(scores.shape[0])
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    ranks = rankdata(scores, method='average')
    sum_pos_ranks = float(ranks[positives_mask].sum())
    auc = (sum_pos_ranks - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)
    if not np.isfinite(auc):
        return 0.5
    return float(np.clip(auc, 0.0, 1.0))


def compute_distortion_roc_auc(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    group_col: str = 'dist_type',
    *,
    global_feature_ids: Optional[List[int]] = None,
    level: str = 'image',
    feature_chunk_size: int = 512,
    show_progress_bars: bool = True,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """Compute one-vs-rest ROC-AUC between feature activations and distortion categories.

    Returns a DataFrame with shape (n_categories, n_features), values in [0, 1].
    """
    cached = load_parquet_cache(cache_path, label='roc auc')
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

    n_samples, n_features = work_codes.shape
    n_cats = len(unique_categories)

    if feature_chunk_size <= 0:
        raise ValueError(f'feature_chunk_size must be > 0, got {feature_chunk_size}')

    auc_mat = np.empty((n_cats, n_features), dtype=np.float32)

    for start in tqdm(range(0, n_features, feature_chunk_size), desc='Computing ROC-AUC', unit='chunk', disable=not show_progress_bars):
        end = min(start + feature_chunk_size, n_features)
        if sp.issparse(work_codes):
            x_values = work_codes[:, start:end].toarray().astype(np.float32, copy=False)
        else:
            x_values = np.asarray(work_codes[:, start:end], dtype=np.float32)

        for cat_i in range(n_cats):
            positives_mask = (cat_idx == cat_i)
            chunk_auc = np.empty((end - start,), dtype=np.float32)
            for local_fid in range(end - start):
                chunk_auc[local_fid] = _auc_from_scores(x_values[:, local_fid], positives_mask)
            auc_mat[cat_i, start:end] = chunk_auc

    result = pd.DataFrame(auc_mat, index=unique_categories, columns=feature_names)

    save_parquet_cache(result, cache_path, label='roc auc')

    return result
