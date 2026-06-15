"""IoU (Intersection over Union) computation for feature selection based on spatial distortion masks."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from tqdm.auto import tqdm

from analysis.datasets import distortion_types_mapping_qground, distortion_types_mapping_srground
from analysis.cache_utils import load_parquet_cache, save_parquet_cache
from analysis.features.feature_indexing import FeatureMatrix


_QGROUND_TYPE_TO_LABEL = {
    dist_type: label_id
    for label_id, dist_type in distortion_types_mapping_qground.items()
    if label_id > 0
}

_SRGROUND_TYPE_TO_LABEL = {
    dist_type: label_id
    for label_id, dist_type in distortion_types_mapping_srground.items()
    if label_id > 0
}

_SPATIAL_MASK_DATASETS = frozenset({'QGround', 'SRGround'})


def _binarize_activations(
    feature_activations: np.ndarray,
) -> np.ndarray:
    """
    Binarize feature activations.
    Uses threshold > 0 since ReLU already ensures non-negative values.
    
    Args:
        feature_activations: Shape (n_patches,) or (n_samples, n_patches)
        
    Returns:
        Binary array with same shape as input
    """
    return (feature_activations > 0).astype(np.uint8)


def _mask_label_for_dist_type(dist_type: Optional[str]) -> Optional[int]:
    if dist_type is None:
        return None

    dist_type = str(dist_type)
    if dist_type == 'background':
        return 0

    if dist_type in _QGROUND_TYPE_TO_LABEL:
        return _QGROUND_TYPE_TO_LABEL[dist_type]

    if dist_type in _SRGROUND_TYPE_TO_LABEL:
        return _SRGROUND_TYPE_TO_LABEL[dist_type]

    # KADID / local KADID are binary masks: any non-background distortion is label 1.
    return 1



def _compute_patch_iou(
    activation_binary: np.ndarray,
    mask_binary: np.ndarray,
) -> float:
    """
    Compute IoU (Jaccard index) between binary activation and binary mask.
    
    Args:
        activation_binary: Shape (n_patches,) - binary feature activation map
        mask_binary: Shape (n_patches,) - binary distortion mask
        
    Returns:
        IoU score in [0, 1]
    """
    intersection = np.logical_and(activation_binary, mask_binary).sum()
    union = np.logical_and(activation_binary, mask_binary).sum() + np.logical_xor(activation_binary, mask_binary).sum()
    
    if union == 0:
        return 0.0
    
    return float(intersection / union)


def _compute_iou_batch_torch(
    activation_binary: torch.Tensor,
    mask_binary: torch.Tensor,
) -> torch.Tensor:
    """Compute IoU for a batch of features against one binary mask.

    activation_binary: bool tensor with shape (n_features, n_patches)
    mask_binary: bool tensor with shape (n_patches,)
    """
    if activation_binary.ndim != 2:
        raise ValueError(f'activation_binary must be 2D, got {activation_binary.shape}')
    if mask_binary.ndim != 1:
        raise ValueError(f'mask_binary must be 1D, got {mask_binary.shape}')

    mask_row = mask_binary.unsqueeze(0)
    intersection = torch.logical_and(activation_binary, mask_row).sum(dim=1)
    union = torch.logical_or(activation_binary, mask_row).sum(dim=1)
    iou = torch.zeros_like(union, dtype=torch.float32)
    nonzero = union > 0
    iou[nonzero] = intersection[nonzero].float() / union[nonzero].float()
    return iou


def _load_patch_mask_for_group(
    group_df: pd.DataFrame,
    target_dist_type: Optional[str] = None,
    *,
    dataset: str,
) -> np.ndarray:
    """Return a flattened binary patch mask for one image group.

    Requires a cached patch-level label map.
    """
    if 'patch_mask_label' in group_df.columns:
        patch_labels = group_df['patch_mask_label'].values.astype(np.uint8)
    elif 'patch_is_distorted' in group_df.columns:
        patch_labels = group_df['patch_is_distorted'].values.astype(np.uint8)
    else:
        raise ValueError(
            "IoU requires either 'patch_mask_label' or 'patch_is_distorted' in metadata. "
            "Rebuild the cache with patch-level labels or distorted-patch flags."
        )

    dataset_name = str(dataset).strip()
    if dataset_name not in _SPATIAL_MASK_DATASETS:
        return (patch_labels > 0).astype(np.uint8)

    target_label = _mask_label_for_dist_type(target_dist_type)
    if target_label is None:
        return (patch_labels > 0).astype(np.uint8)
    if target_label == 0:
        return np.zeros_like(patch_labels, dtype=np.uint8)
    return (patch_labels == target_label).astype(np.uint8)

CREATE_IOU_CACHE_IF_MISSING: bool = True

def compute_iou_per_feature(
    features: FeatureMatrix,
    meta_df: pd.DataFrame,
    spatial_shape: Tuple[int, int],
    group_col: str = 'dist_type',
    *,
    global_feature_ids: Optional[List[int]] = None,
    feature_batch_size: int = 1024,
    show_progress_bars: bool = True,
    cache_path: Optional[str] = None,
    dataset: str,
    create_cache_if_missing: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Compute per-feature IoU scores grouped by distortion type or group.
    
    This function:
    1. Iterates through each feature
    2. For each image with mask data, computes IoU between feature activation and mask
    3. Groups IoU scores by distortion type/group
    4. Computes median IoU per feature per distortion type/group
    
    Args:
        features: Activations with global SAE id per column
        meta_df: DataFrame with metadata including 'dist_type', 'dist_group', 'image_idx', 'patch_is_distorted'
        spatial_shape: Tuple (patch_h, patch_w) for activation grid size
        group_col: Column to group by ('dist_type' or 'dist_group')
        global_feature_ids: optional subset of globals to compute (default: all columns)
        feature_batch_size: Number of features to evaluate together on torch
        
    Returns:
        DataFrame with shape (n_groups, n_features) where rows are distortion types/groups 
        and columns are feature IDs, values are median IoU
    """
    cached = load_parquet_cache(cache_path, label='iou')
    if cached is not None:
        return cached

    # Decide whether to create cache when missing. Priority:
    # 1) explicit function arg, 2) module-level global flag, 3) default True
    if create_cache_if_missing is None:
        create_cache = bool(CREATE_IOU_CACHE_IF_MISSING)
    else:
        create_cache = bool(create_cache_if_missing)

    if not create_cache:
        # If we shouldn't build missing caches, return empty DataFrame so
        # callers can detect absence of IoU data without triggering heavy compute.
        return pd.DataFrame()

    work = features.subset(global_feature_ids)
    feature_codes = work.codes
    global_labels = list(work.column_feature_ids)
    column_indices = list(range(work.n_features))

    n_samples, _n_features = feature_codes.shape
    _patch_h, _patch_w = spatial_shape
    n_patches = _patch_h * _patch_w
    
    if 'patch_mask_label' not in meta_df.columns and 'patch_is_distorted' not in meta_df.columns:
        raise ValueError(
            "Meta DataFrame must contain either 'patch_mask_label' or 'patch_is_distorted' column for IoU computation. "
            "Rebuild the cache with patch-level labels or distorted-patch flags."
        )
    
    # Group metadata by image for efficient processing
    image_groups = meta_df.groupby('image_idx')
    
    # Track IoU scores: {group_value: {feature_id: [iou_scores]}}
    iou_scores_by_group: Dict[str, Dict[int, List[float]]] = {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    feature_batch_size = max(1, int(feature_batch_size))

    image_payloads = []
    for image_idx, group_df in image_groups:
        sample_indices = group_df.index.to_numpy()
        if len(group_df) != n_patches:
            raise ValueError(
                f"Patch row count mismatch for image_idx={image_idx}: got {len(group_df)}, expected {n_patches}. "
                "Rebuild the cache."
            )
        image_payloads.append((group_df, sample_indices))

    dataset_name = str(dataset).strip()
    spatial_mask_dataset = dataset_name in _SPATIAL_MASK_DATASETS

    for feature_start in tqdm(
        range(0, len(column_indices), feature_batch_size),
        desc='Computing IoU batches',
        unit='batch',
        disable=not show_progress_bars,
    ):
        batch_col_indices = column_indices[feature_start:feature_start + feature_batch_size]
        batch_global_labels = global_labels[feature_start:feature_start + feature_batch_size]
        for group_df, sample_indices in image_payloads:
            img_feature_block = feature_codes[sample_indices][:, batch_col_indices]
            if sp.issparse(img_feature_block):
                img_feature_block = img_feature_block.toarray()
            else:
                img_feature_block = np.asarray(img_feature_block)

            act_binary = torch.as_tensor(
                img_feature_block.T > 0,
                device=device,
                dtype=torch.bool,
            )

            group_values = group_df[group_col].unique()
            for group_val in group_values:
                group_key = str(group_val)
                if spatial_mask_dataset:
                    target_dist_type = group_key
                elif 'dist_type' in group_df.columns and len(group_df) > 0:
                    target_dist_type = str(group_df['dist_type'].iloc[0])
                else:
                    target_dist_type = None

                patch_masks = _load_patch_mask_for_group(
                    group_df,
                    target_dist_type=target_dist_type,
                    dataset=dataset,
                )
                mask_binary = torch.as_tensor(patch_masks > 0, device=device, dtype=torch.bool)
                iou_batch = _compute_iou_batch_torch(act_binary, mask_binary).detach().cpu().numpy()

                if group_key not in iou_scores_by_group:
                    iou_scores_by_group[group_key] = {}

                group_bucket = iou_scores_by_group[group_key]
                for local_idx, global_id in enumerate(batch_global_labels):
                    if global_id not in group_bucket:
                        group_bucket[global_id] = []
                    group_bucket[global_id].append(float(iou_batch[local_idx]))
    
    # Aggregate scores: compute median per feature per group
    result_data = {}
    for group_key in sorted(iou_scores_by_group.keys()):
        row = {}
        for global_id in global_labels:
            scores = iou_scores_by_group[group_key].get(global_id, [])
            if scores:
                row[global_id] = float(np.median(scores))
            else:
                row[global_id] = np.nan
        result_data[group_key] = row
    
    if not result_data:
        return pd.DataFrame()
    
    # Create result DataFrame
    iou_df = pd.DataFrame(result_data).T
    iou_df.index.name = group_col
    save_parquet_cache(iou_df, cache_path, label='iou')
    return iou_df


def compute_iou_per_distortion_type_and_feature(
    features: FeatureMatrix,
    meta_df: pd.DataFrame,
    spatial_shape: Tuple[int, int],
    group_col: str = 'dist_type',
    *,
    global_feature_ids: Optional[List[int]] = None,
    feature_batch_size: int = 1024,
    show_progress_bars: bool = True,
    cache_path: Optional[str] = None,
    dataset: str,
    create_cache_if_missing: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Compute per-feature median IoU scores, organized by distortion type or group.
    
    Args:
        feature_codes: Sparse matrix of shape (n_samples, n_features)
        meta_df: Metadata DataFrame with 'dist_type', 'dist_group', 'image_idx', 'patch_is_distorted' columns
        spatial_shape: (patch_h, patch_w) grid dimensions
        group_col: Column name for grouping ('dist_type' or 'dist_group')
        global_feature_ids: optional subset of globals to compute

    Returns:
        DataFrame with shape (n_distortion_types, n_features) where values are median IoU
    """
    return compute_iou_per_feature(
        features=features,
        meta_df=meta_df,
        spatial_shape=spatial_shape,
        group_col=group_col,
        global_feature_ids=global_feature_ids,
        feature_batch_size=feature_batch_size,
        show_progress_bars=show_progress_bars,
        cache_path=cache_path,
        dataset=dataset,
        create_cache_if_missing=create_cache_if_missing,
    )
