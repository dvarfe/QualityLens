"""Helpers for paired original-vs-distorted SAE activation comparisons."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from analysis.cache_utils import load_parquet_cache, save_parquet_cache
from analysis.features.feature_indexing import FeatureMatrix


def infer_original_image_path(distorted_img_path: str | Path) -> str | None:
    """Infer the KADID-style original image path from a distorted image path."""
    path = Path(distorted_img_path)
    match = re.match(r'(I\d+)_\d+_\d+\.png$', path.name, re.IGNORECASE)
    if match:
        return str(path.with_name(f'{match.group(1)}.png'))

    local_match = re.match(r'(I\d+)_\d+_dist\.png$', path.name, re.IGNORECASE)
    if local_match:
        return str(path.with_name(f'{local_match.group(1)}.png'))

    return None


def _extract_pair_path(dist_row: pd.Series, distorted_path_col: str) -> str | None:
    if 'original_img_path' in dist_row and pd.notna(dist_row['original_img_path']):
        return str(dist_row['original_img_path'])
    if distorted_path_col in dist_row and pd.notna(dist_row[distorted_path_col]):
        return infer_original_image_path(str(dist_row[distorted_path_col]))
    return None


def _delta_vector(
    distorted_vec: np.ndarray,
    original_vec: np.ndarray,
    delta_mode: str,
) -> np.ndarray:
    if delta_mode == 'abs':
        return np.abs(distorted_vec - original_vec)
    if delta_mode == 'signed':
        return distorted_vec - original_vec
    if delta_mode == 'relative':
        denom = np.abs(original_vec) + 1e-8
        return (distorted_vec - original_vec) / denom
    raise ValueError("delta_mode must be one of {'abs', 'signed', 'relative'}")


def _aggregate_by_category(
    category_to_rows: Mapping[str, List[np.ndarray]],
    feature_names: Sequence[object],
) -> pd.DataFrame:
    rows = []
    index = []
    for category, category_rows in category_to_rows.items():
        if not category_rows:
            continue
        stacked = np.stack(category_rows, axis=0).astype(np.float32, copy=False)
        rows.append(stacked.mean(axis=0).astype(np.float32, copy=False))
        index.append(category)

    if not rows:
        return pd.DataFrame(columns=feature_names)

    return pd.DataFrame(np.stack(rows, axis=0), index=index, columns=feature_names)


def build_paired_delta_tables(
    distorted_meta: pd.DataFrame,
    distorted: FeatureMatrix,
    original_meta: pd.DataFrame,
    original: FeatureMatrix,
    *,
    group_cols: Sequence[str] = ('dist_type', 'dist_group'),
    global_feature_ids: Sequence[int] | None = None,
    delta_mode: str = 'relative',
    level: str = 'patch',
    distorted_path_col: str = 'distorted_img_path',
    original_path_col: str = 'original_img_path',
    cache_prefix: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Build category-by-feature paired delta tables from matched original/distorted samples.

    Samples are matched by original image path. If a row does not expose the original path
    explicitly, it is inferred from the distorted filename.
    """
    if level not in {'image', 'patch'}:
        raise ValueError(f"level must be 'image' or 'patch', got {level!r}")

    if distorted.column_feature_ids != original.column_feature_ids:
        raise ValueError('distorted and original FeatureMatrix must share column_feature_ids')
    work_distorted = distorted.subset(global_feature_ids)
    work_original = original.subset(global_feature_ids)
    distorted_codes = work_distorted.codes
    original_codes = work_original.codes
    feature_names = [int(fid) for fid in work_distorted.column_feature_ids]

    if distorted_meta.shape[0] != distorted_codes.shape[0]:
        raise ValueError('distorted_meta and distorted codes must have the same number of rows')
    if original_meta.shape[0] != original_codes.shape[0]:
        raise ValueError('original_meta and original codes must have the same number of rows')

    if distorted_path_col not in distorted_meta.columns:
        raise ValueError(f'distorted_meta must contain {distorted_path_col!r}')

    if original_path_col not in original_meta.columns:
        fallback_cols = [col for col in ('distorted_img_path', 'img_path', 'image_path')
                         if col in original_meta.columns]
        if not fallback_cols:
            raise ValueError(
                f'original_meta must contain {original_path_col!r} or a fallback path column; '
                f'available columns: {sorted(original_meta.columns.tolist())}'
            )
        original_path_col = fallback_cols[0]

    original_groups = original_meta.groupby(original_path_col).indices
    distorted_groups = distorted_meta.groupby(distorted_path_col).indices

    tables: Dict[str, pd.DataFrame] = {}
    for group_col in group_cols:
        table_key = f'paired_{delta_mode}_{group_col}_df'
        table_cache_path = None
        if cache_prefix is not None:
            table_cache_path = f'{cache_prefix}_{delta_mode}_{group_col}_{level}.parquet'
            cached = load_parquet_cache(table_cache_path, label=table_key)
            if cached is not None:
                tables[table_key] = cached
                continue

        if group_col not in distorted_meta.columns:
            raise ValueError(f'distorted_meta must contain {group_col!r}')

        category_to_rows: Dict[str, List[np.ndarray]] = {}
        for distorted_path, distorted_indices in distorted_groups.items():
            first_dist_idx = int(distorted_indices[0])
            original_path = _extract_pair_path(distorted_meta.iloc[first_dist_idx], distorted_path_col)
            if original_path is None:
                continue

            original_indices = original_groups.get(original_path)
            if original_indices is None or len(original_indices) == 0:
                continue

            distorted_rows = np.asarray(distorted_indices, dtype=np.int64)
            original_rows = np.asarray(original_indices, dtype=np.int64)

            if level == 'patch' and 'patch_idx' in distorted_meta.columns and 'patch_idx' in original_meta.columns:
                dist_patch_to_idx = {
                    int(distorted_meta.iloc[row_idx]['patch_idx']): int(row_idx)
                    for row_idx in distorted_rows
                }
                orig_patch_to_idx = {
                    int(original_meta.iloc[row_idx]['patch_idx']): int(row_idx)
                    for row_idx in original_rows
                }
                common_patches = sorted(set(dist_patch_to_idx).intersection(orig_patch_to_idx))
                if not common_patches:
                    continue

                distorted_rows = np.asarray([dist_patch_to_idx[patch_idx]
                                            for patch_idx in common_patches], dtype=np.int64)
                original_rows = np.asarray([orig_patch_to_idx[patch_idx]
                                           for patch_idx in common_patches], dtype=np.int64)
            else:
                n_rows = min(len(distorted_rows), len(original_rows))
                if n_rows == 0:
                    continue
                distorted_rows = distorted_rows[:n_rows]
                original_rows = original_rows[:n_rows]

            distorted_block = distorted_codes[distorted_rows]
            original_block = original_codes[original_rows]
            if sp.issparse(distorted_block):
                distorted_block = distorted_block.toarray()
            if sp.issparse(original_block):
                original_block = original_block.toarray()

            if distorted_block.shape != original_block.shape:
                n_rows = min(distorted_block.shape[0], original_block.shape[0])
                n_cols = min(distorted_block.shape[1], original_block.shape[1])
                distorted_block = distorted_block[:n_rows, :n_cols]
                original_block = original_block[:n_rows, :n_cols]

            if level == 'image':
                distorted_vec = np.asarray(distorted_block.mean(axis=0)).ravel().astype(np.float32, copy=False)
                original_vec = np.asarray(original_block.mean(axis=0)).ravel().astype(np.float32, copy=False)
                delta_rows = [_delta_vector(distorted_vec, original_vec, delta_mode)]
            else:
                delta_rows = [
                    _delta_vector(
                        np.asarray(distorted_block[row_idx], dtype=np.float32),
                        np.asarray(original_block[row_idx], dtype=np.float32),
                        delta_mode,
                    )
                    for row_idx in range(distorted_block.shape[0])
                ]

            category_value = str(distorted_meta.iloc[first_dist_idx][group_col])
            category_to_rows.setdefault(category_value, []).extend(delta_rows)

        table_df = _aggregate_by_category(category_to_rows, feature_names)
        save_parquet_cache(table_df, table_cache_path, label=table_key)
        tables[table_key] = table_df

    return tables
