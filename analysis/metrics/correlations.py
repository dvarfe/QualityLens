"""Correlation computations for SAE feature analysis."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from analysis.cache_utils import load_parquet_cache, save_parquet_cache
from analysis.features.feature_indexing import FeatureMatrix


def _prepare_codes_and_categories(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    group_col: str,
    level: str,
    binarize: bool,
) -> Tuple[sp.csr_matrix | np.ndarray, np.ndarray, List[int], np.ndarray, np.ndarray]:
    codes = features.codes
    feature_names = [int(fid) for fid in features.column_feature_ids]

    if binarize:
        threshold = 0.2  # Такой был в PatchSAE
        print(f'[binarize] Бинаризация с порогом {threshold}')
        if sp.issparse(codes):
            codes = codes.copy()
            codes.data = (codes.data > threshold).astype(np.float32)
            codes.eliminate_zeros()
        else:
            codes = (codes > threshold).astype(np.float32)

    if level == 'image':
        image_idx_arr = meta['image_idx'].values
        rows, cats = [], []
        groups = meta.groupby('image_idx').indices

        for img_idx, _ in groups.items():
            mask = np.where(image_idx_arr == img_idx)[0]
            avg = np.asarray(codes[mask].mean(axis=0)).ravel().astype(np.float32)
            rows.append(avg)
            cats.append(meta.iloc[mask[0]][group_col])

        work_codes = np.stack(rows)
        work_categories = np.array(cats)
    elif level == 'patch':
        work_codes = codes
        work_categories = meta[group_col].values
    else:
        raise ValueError(f"level must be 'image' or 'patch', got {level!r}")

    unique_categories = np.unique(work_categories)
    cat_to_idx = {c: i for i, c in enumerate(unique_categories)}
    cat_idx = np.array([cat_to_idx[c] for c in work_categories], dtype=np.int32)

    return work_codes, work_categories, feature_names, unique_categories, cat_idx


def compute_distortion_correlations(
    meta: pd.DataFrame,
    features: FeatureMatrix,
    group_col: str = 'dist_group',
    *,
    global_feature_ids: Optional[List[int]] = None,
    binarize: bool = False,
    level: str = 'image',
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """Correlations between activations and distortion categories.

    ``features.column_feature_ids[j]`` is the global SAE id for matrix column ``j``.
    ``global_feature_ids`` restricts which globals to include (default: all columns).
    """
    cached = load_parquet_cache(cache_path, label='correlations')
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

    n_cats = len(unique_categories)

    n_samples, _ = work_codes.shape

    one_hot = sp.csr_matrix(
        (np.ones(n_samples, dtype=np.float32), (cat_idx, np.arange(n_samples))),
        shape=(n_cats, n_samples)
    )
    is_sparse = sp.issparse(work_codes)

    feat_mean = np.asarray(work_codes.mean(axis=0)).ravel()
    if is_sparse:
        feat_sq_mean = np.asarray(work_codes.power(2).mean(axis=0)).ravel()
    else:
        feat_sq_mean = (work_codes ** 2).mean(axis=0)
    feat_std = np.sqrt(feat_sq_mean - feat_mean ** 2).clip(min=1e-8)

    product = one_hot @ work_codes
    grouped_sum = product if is_sparse else np.asarray(product).astype(np.float32)

    cat_counts = np.bincount(cat_idx, minlength=n_cats).astype(np.float32)
    cat_mean = cat_counts / n_samples
    cat_std = np.sqrt(cat_mean * (1 - cat_mean)).clip(min=1e-8)

    cov = grouped_sum / n_samples - np.outer(cat_mean, feat_mean)
    corr_mat = cov / np.outer(cat_std, feat_std)

    result = pd.DataFrame(corr_mat.astype(np.float32),
                          index=unique_categories,
                          columns=feature_names)

    save_parquet_cache(result, cache_path, label='correlations')

    return result
