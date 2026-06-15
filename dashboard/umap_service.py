from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from analysis.cache_utils import load_pristine_cache, zero_codes_outside_activation_steps
from analysis.config import dataset_images_root
from analysis.datasets import Kadid10kDataset
from analysis.features.feature_matrix import (
    build_image_feature_matrix,
    build_image_feature_matrix_from_image_idx,
    build_image_feature_matrix_raw,
)
from analysis.features.feature_indexing import FeatureMatrix, global_id_set, global_to_column
from analysis.metrics.correlations import compute_distortion_correlations
from analysis.viz.umap_plot import build_umap_figure, make_thumb_b64 as _make_thumb_b64
from analysis.viz.umap_utils import (
    UMAP_IMAGE_LIMIT,
    UMAP_IMAGE_RANDOM_STATE,
    build_kadid_index_lookup,
    get_or_compute_umap_with_builder,
    select_random_image_indices,
)
from dashboard.model_catalog import (
    _dashboard_default_params,
    get_model_record,
    load_and_filter_model_activations,
    require_model_record,
)
import scipy.sparse as sp
from analysis.models import load_sae

AGGREGATION_MODES = ['mean_acts', 'max', 'sum']
AGGREGATION_MODE_LABELS = {
    'mean_acts': 'Mean activation',
    'max': 'Maximum',
    'sum': 'Sum',
}
DEFAULT_AGGREGATION_MODE = AGGREGATION_MODES[0]
IMAGE_COLOR_MODES = ['dist_group', 'dist_type']
IMAGE_COLOR_MODE_LABELS = {
    'dist_group': 'Distortion group',
    'dist_type': 'Distortion type',
}
FEATURE_COLOR_MODE = 'corr'
DEFAULT_COLOR_MODE = IMAGE_COLOR_MODES[0]
DEFAULT_FEATURE_CORR_SOURCE = 'group'
THUMB_SIZE = 140
CORR_GARBAGE_THRESHOLD = 0.20
FEATURE_UMAP_CORR_LABEL_FILTERED = 'filtered'
FEATURE_UMAP_CORR_LABEL_GARBAGE = 'garbage'
FEATURE_UMAP_FILTERED_HELP = (
    'Feature is absent from the filtered activation cache; '
    'no activation stats or heatmap overlays.'
)
FEATURE_UMAP_GARBAGE_HELP = (
    f'Feature is in the cache but has no strong distortion correlation '
    f'(max |r| < {CORR_GARBAGE_THRESHOLD:.2f}).'
)
FEATURE_UMAP_DEFAULT_LEGENDONLY_CATEGORIES = frozenset({
    FEATURE_UMAP_CORR_LABEL_FILTERED,
    FEATURE_UMAP_CORR_LABEL_GARBAGE,
})

# Activation cache and image previews for dashboard UMAP (images + features modes).
UMAP_DATASET = 'kadid10k'
UMAP_PARAMS = dict(
    n_neighbors=15,
    min_dist=0.1,
    metric='cosine',
    n_components=2,
    init='spectral',
    spread=1.0,
    low_memory=True,
    random_state=42,
)


@dataclass(frozen=True)
class UmapContext:
    metric: str
    dataset: str
    model_key: str
    features: FeatureMatrix
    image_row_indices: tuple[tuple[int, ...], ...]
    image_idx_arr: np.ndarray
    selected_image_idx: tuple[int, ...]
    n_images_used: int
    n_features_total: int
    dist_type_arr: np.ndarray
    dist_group_arr: np.ndarray
    dist_level_arr: np.ndarray
    mos_arr: np.ndarray
    umap_cache_dir: Path
    dataset_cache_dir: Path
    kadid_ds: Any | None
    meta_df: pd.DataFrame
    use_reference_delta: bool
    delta_codes: Any | None = None
    pristine_meta_df: pd.DataFrame | None = None
    pristine_features: FeatureMatrix | None = None
    kadid_image_idx: np.ndarray | None = None


def _resolve_kadid_dataset(
    dataset: str,
    n_images_used: int,
    kadid_images_path: str,
    crop_size: int,
    min_distortion_level: int,
):
    if 'kadid' not in str(dataset).lower():
        return None
    try:
        kadid_ds = Kadid10kDataset(
            kadid_images_path,
            crop_size=crop_size,
            min_distortion_level=min_distortion_level,
        )
        if n_images_used > len(kadid_ds):
            return None
        return kadid_ds
    except Exception:
        return None


def empty_umap_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        template='plotly_white',
        autosize=True,
        margin=dict(l=40, r=24, t=96, b=92),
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
                font=dict(size=15),
            )
        ],
    )
    return figure


def _compact_meta_image_indices(meta_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remap ``image_idx`` to dense 0..n-1 after row-level cache filters (e.g. dist_level)."""
    image_idx_arr = meta_df['image_idx'].to_numpy(dtype=np.int64)
    unique_ids = np.unique(image_idx_arr)
    if unique_ids.size == 0:
        raise ValueError('meta_df has no image_idx values')

    dense_map = {int(orig): i for i, orig in enumerate(unique_ids.tolist())}
    meta_out = meta_df.copy()
    meta_out['image_idx'] = np.fromiter(
        (dense_map[int(v)] for v in image_idx_arr),
        dtype=np.int32,
        count=len(image_idx_arr),
    )
    return meta_out, int(unique_ids.size)


def _image_labels_from_meta(meta_df, n_images_used: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    first_rows = meta_df.groupby('image_idx', sort=True).first()
    expected_index = np.arange(n_images_used, dtype=np.int32)
    if first_rows.shape[0] != n_images_used:
        raise ValueError(
            f'Expected {n_images_used} images in meta_df, found {first_rows.shape[0]} unique image_idx values'
        )
    first_rows = first_rows.reindex(expected_index)

    def _column(name: str) -> np.ndarray:
        return first_rows[name].to_numpy()

    dist_type_arr = _column('dist_type')
    dist_group_arr = _column('dist_group')
    dist_level_arr = _column('dist_level')
    mos_arr = _column('mos').astype(float)
    return dist_type_arr, dist_group_arr, dist_level_arr, mos_arr


def _build_image_row_indices(image_idx_arr: np.ndarray, n_images_used: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(int(v) for v in np.flatnonzero(image_idx_arr == img_i).astype(np.int32))
        for img_i in range(n_images_used)
    )


def _build_reference_row_indices(
    distorted_meta_df: pd.DataFrame,
    pristine_meta_df: pd.DataFrame,
) -> np.ndarray:
    required_cols = ('original_img_path', 'patch_idx')
    missing_distorted = [col for col in required_cols if col not in distorted_meta_df.columns]
    missing_pristine = [col for col in required_cols if col not in pristine_meta_df.columns]
    if missing_distorted:
        raise ValueError(f'distorted_meta_df missing required columns for reference matching: {missing_distorted}')
    if missing_pristine:
        raise ValueError(f'pristine_meta_df missing required columns for reference matching: {missing_pristine}')

    distorted_keys = distorted_meta_df.loc[:, required_cols].copy()
    distorted_keys['_distorted_row'] = np.arange(len(distorted_keys), dtype=np.int64)
    pristine_keys = pristine_meta_df.loc[:, required_cols].copy()
    pristine_keys['_pristine_row'] = np.arange(len(pristine_keys), dtype=np.int64)

    if pristine_keys.duplicated(subset=list(required_cols)).any():
        raise ValueError('pristine_meta_df contains duplicate (original_img_path, patch_idx) keys')

    merged = distorted_keys.merge(
        pristine_keys,
        on=list(required_cols),
        how='left',
        sort=False,
        validate='many_to_one',
    )
    if merged['_pristine_row'].isna().any():
        missing = int(merged['_pristine_row'].isna().sum())
        raise ValueError(
            f'Unable to match {missing} distorted rows to pristine rows using (original_img_path, patch_idx)'
        )

    return merged['_pristine_row'].to_numpy(dtype=np.int64)


def _build_reference_delta_matrix(
    distorted: FeatureMatrix,
    distorted_image_row_indices: tuple[tuple[int, ...], ...],
    distorted_meta_df: pd.DataFrame,
    pristine: FeatureMatrix,
    pristine_meta_df: pd.DataFrame,
    n_images_used: int,
    aggregation_mode: str,
) -> np.ndarray:

    if 'image_idx' not in distorted_meta_df.columns:
        raise ValueError('distorted_meta_df missing required column "image_idx" for patch-level delta computation')

    if sp.issparse(distorted.codes):
        distorted_dense = np.asarray(distorted.codes.toarray(), dtype=np.float32)
    else:
        distorted_dense = np.asarray(distorted.codes, dtype=np.float32, copy=False)

    if sp.issparse(pristine.codes):
        pristine_dense = np.asarray(pristine.codes.toarray(), dtype=np.float32)
    else:
        pristine_dense = np.asarray(pristine.codes, dtype=np.float32, copy=False)

    pristine_row_indices = _build_reference_row_indices(distorted_meta_df, pristine_meta_df)
    delta_dense = np.array(distorted_dense, dtype=np.float32, copy=True)
    delta_dense -= pristine_dense[pristine_row_indices]

    delta_features = FeatureMatrix(
        codes=sp.csr_matrix(delta_dense),
        column_feature_ids=distorted.column_feature_ids,
    )
    return build_image_feature_matrix_raw(
        delta_features,
        distorted_image_row_indices,
        n_images_used,
        aggregation_mode,
    )


@lru_cache(maxsize=32)
def load_umap_context(
    metric: str,
    dataset: str,
    model_key: str,
    feature_filters: Optional[list] = None,
    kadid_min_dist_level: Optional[int] = None,
    kadid_max_dist_level: Optional[int] = None,
    activation_steps_to_keep: Optional[list] = None,
    kadid_images_path: Optional[str] = None,
    crop_size: Optional[int] = None,
    use_reference_delta: bool = True,
) -> UmapContext:
    record = require_model_record(metric, model_key)

    default_cfg = _dashboard_default_params()
    keep_steps = list(
        activation_steps_to_keep
        if activation_steps_to_keep is not None
        else default_cfg.ACTIVATION_STEPS_TO_KEEP
    )

    filtered = load_and_filter_model_activations(
        record.checkpoint_path,
        dataset,
        requested_filters=feature_filters,
        min_distortion_level=kadid_min_dist_level,
        max_distortion_level=kadid_max_dist_level,
        activation_steps_to_keep=keep_steps,
    )

    features = filtered.features
    codes_csr = features.codes

    meta_df = filtered.meta_df
    if 'image_idx' not in meta_df.columns:
        raise ValueError('Activation cache metadata is missing required column "image_idx"')

    image_idx_arr = meta_df['image_idx'].to_numpy(dtype=np.int64)
    max_images = int(image_idx_arr.max()) + 1
    selected_image_idx = select_random_image_indices(
        max_images,
        limit=UMAP_IMAGE_LIMIT,
        random_state=UMAP_IMAGE_RANDOM_STATE,
    )
    row_mask = np.isin(image_idx_arr, selected_image_idx)
    dense_map = {int(orig): i for i, orig in enumerate(selected_image_idx.tolist())}
    meta_df = meta_df.loc[row_mask].copy()
    meta_df['image_idx'] = meta_df['image_idx'].map(lambda v: dense_map[int(v)]).astype(np.int32)
    codes_csr = codes_csr[row_mask]
    features = FeatureMatrix(
        codes=codes_csr,
        column_feature_ids=features.column_feature_ids,
    )
    n_images_used = int(selected_image_idx.size)
    image_idx_arr = meta_df['image_idx'].to_numpy(dtype=np.int32)
    n_features_total = features.n_features

    if meta_df.shape[0] != features.codes.shape[0]:
        raise ValueError(
            f'meta_df rows ({meta_df.shape[0]}) must match codes rows ({features.codes.shape[0]})'
        )
    image_row_indices = _build_image_row_indices(image_idx_arr, n_images_used)

    dist_type_arr, dist_group_arr, dist_level_arr, mos_arr = _image_labels_from_meta(meta_df, n_images_used)
    dataset_cache_dir = Path(record.checkpoint_path) / 'cache' / dataset
    umap_cache_dir = Path(record.checkpoint_path) / 'cache' / 'umap_cache'

    pristine_meta_df: pd.DataFrame | None = None
    pristine_features: FeatureMatrix | None = None
    delta_codes: Any | None = None
    if use_reference_delta:
        try:
            pristine_meta_df, pristine_codes, pristine_steps = load_pristine_cache(str(filtered.cache_base_path), return_activation_steps=True)
            pristine_codes = zero_codes_outside_activation_steps(
                pristine_codes,
                pristine_steps,
                keep_steps,
            )
            pristine_full = FeatureMatrix.from_codes(pristine_codes)
            pristine_features = pristine_full.subset(list(features.column_feature_ids))

            if pristine_features.n_features != n_features_total:
                raise ValueError(
                    f'Pristine and distorted feature dimensions differ: {pristine_features.n_features} != {n_features_total}'
                )
            pristine_row_indices = _build_reference_row_indices(meta_df, pristine_meta_df)
            delta_codes = features.codes - pristine_features.codes[pristine_row_indices]
        except Exception as exc:
            print(f'[umap] reference delta unavailable, falling back to raw features: {exc}')
            use_reference_delta = False
            pristine_meta_df = None
            pristine_features = None
            delta_codes = None

    kadid_ds = _kadid_dataset_for_context_cached(
        metric,
        model_key,
        dataset,
        n_images_used,
    )
    kadid_image_idx = build_kadid_index_lookup(meta_df, kadid_ds, n_images_used)

    return UmapContext(
        metric=metric,
        dataset=dataset,
        model_key=model_key,
        features=features,
        image_row_indices=image_row_indices,
        image_idx_arr=image_idx_arr,
        selected_image_idx=tuple(int(v) for v in selected_image_idx.tolist()),
        n_images_used=n_images_used,
        n_features_total=n_features_total,
        dist_type_arr=dist_type_arr,
        dist_group_arr=dist_group_arr,
        dist_level_arr=dist_level_arr,
        mos_arr=mos_arr,
        umap_cache_dir=umap_cache_dir,
        dataset_cache_dir=dataset_cache_dir,
        kadid_ds=kadid_ds,
        meta_df=meta_df,
        use_reference_delta=use_reference_delta,
        delta_codes=delta_codes,
        pristine_meta_df=pristine_meta_df,
        pristine_features=pristine_features,
        kadid_image_idx=kadid_image_idx,
    )


@lru_cache(maxsize=16)
def _kadid_dataset_for_context_cached(
    metric: str,
    model_key: str,
    dataset: str,
    n_images_used: int,
) -> Any:
    if 'kadid' not in str(dataset).lower():
        return None
    record = get_model_record(metric, model_key)
    if record is None:
        return None
    try:
        default_cfg = _dashboard_default_params()
        images_root = dataset_images_root(default_cfg.DATASETS_ROOT, dataset)
        return _resolve_kadid_dataset(
            dataset,
            n_images_used,
            images_root,
            default_cfg.CROP_SIZE,
            default_cfg.KADID_MIN_DISTORTION_LEVEL,
        )
    except Exception:
        return None


def _kadid_dataset_for_context(context: UmapContext) -> Any:
    return _kadid_dataset_for_context_cached(
        context.metric,
        context.model_key,
        context.dataset,
        int(context.n_images_used),
    )


def _labels_for_color_mode(context: UmapContext, color_mode: str) -> np.ndarray:
    if color_mode == 'dist_group':
        return context.dist_group_arr
    return context.dist_type_arr


@lru_cache(maxsize=16)
def _resolve_feature_atoms_cached(
    metric: str,
    model_key: str,
    dataset: str,
) -> tuple[np.ndarray, tuple[int, ...]]:
    record = require_model_record(metric, model_key)
    checkpoint_path = Path(record.checkpoint_path)
    sae = load_sae(checkpoint_path=str(checkpoint_path), device='cpu')
    try:
        decoder_weight = sae.decoder.weight
    except AttributeError:
        decoder_weight = getattr(sae, 'W', None)
        if decoder_weight is None:
            raise AttributeError('Unable to find decoder weights on SAE model')
        decoder_weight = decoder_weight.mT

    atoms = decoder_weight.detach().cpu().numpy().T
    aligned_ids = tuple(range(int(atoms.shape[0])))
    return atoms, aligned_ids


def _feature_stats_all_columns(context: UmapContext) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column activation stats; column index aligns with global ids in context.features."""
    if sp.issparse(context.features.codes):
        dense = np.asarray(context.features.codes.toarray(), dtype=np.float32)
    else:
        dense = np.asarray(context.features.codes, dtype=np.float32, copy=False)

    return dense.mean(axis=0), dense.std(axis=0), (dense != 0).mean(axis=0)


def _feature_stats_for_ids(
    context: UmapContext,
    feature_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_all, std_all, nz_all = _feature_stats_all_columns(context)
    col_ids = list(context.features.column_feature_ids)
    n = len(feature_ids)
    means = np.zeros(n, dtype=np.float32)
    stds = np.zeros(n, dtype=np.float32)
    nonzeros = np.zeros(n, dtype=np.float32)
    for i, fid in enumerate(feature_ids):
        col = global_to_column(col_ids, int(fid))
        if col is None or col >= mean_all.shape[0]:
            continue
        means[i] = float(mean_all[col])
        stds[i] = float(std_all[col])
        nonzeros[i] = float(nz_all[col])
    return means, stds, nonzeros


def _feature_umap_cache_signature(metric: str, model_key: str, dataset: str) -> dict[str, object]:
    """Cache fingerprint for decoder-atom UMAP (matches notebook 07)."""
    atoms, _aligned = _resolve_feature_atoms_cached(metric, model_key, dataset)
    return {
        'n_feature_atoms': int(atoms.shape[0]),
        'atom_dim': int(atoms.shape[1]),
    }


def _feature_stats(context: UmapContext) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _feature_stats_cached(context.metric, context.dataset, context.model_key)


@lru_cache(maxsize=32)
def _feature_stats_cached(
    metric: str,
    dataset: str,
    model_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context = load_umap_context(metric, dataset, model_key, use_reference_delta=False)
    return _feature_stats_all_columns(context)


def _feature_marker_sizes(mean_feats: np.ndarray) -> np.ndarray:
    mean_feats = np.asarray(mean_feats, dtype=float)
    if mean_feats.size == 0:
        return mean_feats
    spread = float(np.ptp(mean_feats))
    if spread <= 0:
        return np.full_like(mean_feats, 10.0, dtype=float)
    return 8.0 + 16.0 * (mean_feats - float(np.min(mean_feats))) / spread


def _feature_similarity_cache_path(context: UmapContext, source: str = 'type') -> str:
    if source == 'type':
        return str(context.dataset_cache_dir / 'corr_type.parquet')
    if source == 'group':
        return str(context.dataset_cache_dir / 'corr_group.parquet')
    raise ValueError(f"source must be 'type' or 'group', got {source!r}")


@lru_cache(maxsize=64)
def _dist_type_to_group_map_cached(metric: str, dataset: str, model_key: str) -> dict[str, str]:
    """Return canonical dist_type -> dist_group mapping for the dataset.

    Prefer the canonical mapping from `analysis.datasets` over any empirical
    pairs in activation-cache metadata.
    """
    dataset_name = str(dataset or "").lower()
    try:
        from analysis.datasets import available_distortions, available_distortions_qground, available_distortions_srground
    except Exception:
        return {}

    if dataset_name == "qground":
        return {str(k): str(v) for k, v in available_distortions_qground.items()}
    if dataset_name == "srground":
        return {str(k): str(v) for k, v in available_distortions_srground.items()}
    # default (Kadid-like) mapping
    return {str(k): str(v) for k, v in available_distortions.items()}


def _feature_top_corr_labels(
    context: UmapContext,
    source: str = 'type',
    feature_ids: list[int] | None = None,
) -> np.ndarray:
    source = str(source or 'type')
    if source not in {'type', 'group'}:
        source = 'type'

    ids = [int(fid) for fid in (feature_ids if feature_ids is not None else context.features.column_feature_ids)]

    # Correlations can only be computed for features present in activation cache.
    available_ids = [fid for fid in ids if context.features.global_to_column(int(fid)) is not None]
    if not available_ids:
        return np.asarray(['filtered'] * len(ids), dtype=object)

    if source == 'group':
        type_labels = _feature_top_corr_labels(context, source='type', feature_ids=ids)
        type_to_group = _dist_type_to_group_map_cached(context.metric, context.dataset, context.model_key)
        out: list[str] = []
        for label in type_labels.tolist():
            s = str(label)
            if s in {'filtered', 'garbage'}:
                out.append(s)
                continue
            out.append(type_to_group.get(s, 'filtered'))
        return np.asarray(out, dtype=object)

    cache_path = _feature_similarity_cache_path(context, source=source)
    group_col = 'dist_type' if source == 'type' else 'dist_group'
    corr_df = compute_distortion_correlations(
        meta=context.meta_df,
        features=context.features,
        group_col=group_col,
        global_feature_ids=available_ids,
        level='image',
        cache_path=cache_path,
    )

    top_labels: list[str] = []
    for fid in ids:
        if context.features.global_to_column(int(fid)) is None:
            top_labels.append('filtered')
            continue

        series = None
        key_str = str(int(fid))
        if key_str in corr_df.columns:
            series = corr_df[key_str]
        elif int(fid) in corr_df.columns:
            series = corr_df[int(fid)]

        if series is None:
            top_labels.append('filtered')
            continue

        values = pd.to_numeric(series, errors='coerce').fillna(0.0)
        if len(values) == 0:
            top_labels.append('filtered')
            continue

        metric_col = values.abs()
        top_cat = str(metric_col.idxmax())
        top_score = float(metric_col.max())
        if top_score < CORR_GARBAGE_THRESHOLD:
            top_labels.append('garbage')
        else:
            top_labels.append(top_cat)

    return np.asarray(top_labels, dtype=object)


def _umap_codes_for_signature(context: UmapContext):
    if context.use_reference_delta and context.delta_codes is not None:
        return context.delta_codes
    return context.features.codes


def _images_umap_cache_id(context: UmapContext, aggregation_mode: str) -> str:
    if context.use_reference_delta and context.delta_codes is not None:
        return f'grid_delta_agg_{aggregation_mode}'
    return f'grid_raw_agg_{aggregation_mode}'


def _umap_cache_signature(context: UmapContext) -> dict[str, object]:
    codes_for_sig = _umap_codes_for_signature(context)
    signature: dict[str, object] = {
        'codes_shape': tuple(int(v) for v in codes_for_sig.shape),
        'n_images_used': int(context.n_images_used),
        'n_features_total': int(context.n_features_total),
        'use_reference_delta': bool(context.use_reference_delta),
        'image_selection': 'random',
        'random_state': int(UMAP_IMAGE_RANDOM_STATE),
        'selected_image_idx': [int(v) for v in context.selected_image_idx],
        'feature_ids': [int(fid) for fid in context.features.column_feature_ids],
    }
    if context.pristine_features is not None:
        signature['pristine_codes_shape'] = tuple(int(v) for v in context.pristine_features.codes.shape)
    return signature


def _build_images_umap_matrix(context: UmapContext, aggregation_mode: str) -> np.ndarray:
    codes = _umap_codes_for_signature(context)
    return build_image_feature_matrix_from_image_idx(
        codes,
        context.image_idx_arr,
        context.n_images_used,
        aggregation_mode,
    )


def get_or_compute_umap(context: UmapContext, aggregation_mode: str) -> dict[str, object]:
    cache_id = _images_umap_cache_id(context, aggregation_mode)

    return get_or_compute_umap_with_builder(
        lambda: _build_images_umap_matrix(context, aggregation_mode),
        UMAP_PARAMS,
        cache_dir=context.umap_cache_dir,
        cache_id=cache_id,
        cache_signature=_umap_cache_signature(context),
    )


def get_or_compute_feature_umap(
    metric: str,
    model_key: str,
    dataset: str,
    umap_cache_dir: Path,
) -> dict[str, object]:
    cache_id = 'features_grid'

    def _build_atoms() -> np.ndarray:
        atoms, _aligned = _resolve_feature_atoms_cached(metric, model_key, dataset)
        return atoms

    info = get_or_compute_umap_with_builder(
        _build_atoms,
        UMAP_PARAMS,
        cache_dir=umap_cache_dir,
        cache_id=cache_id,
        cache_signature=_feature_umap_cache_signature(metric, model_key, dataset),
    )
    _atoms, aligned = _resolve_feature_atoms_cached(metric, model_key, dataset)
    expected_n = len(aligned)
    emb = np.asarray(info['embedding_2d'])
    if emb.shape[0] != expected_n:
        features = _build_atoms()
        if features.shape[0] == expected_n:
            from analysis.viz.umap_utils import compute_umap_from_features

            recomputed = compute_umap_from_features(features, UMAP_PARAMS)
            info = {**info, **recomputed, 'x_shape': tuple(features.shape)}
        else:
            n = min(int(emb.shape[0]), expected_n)
            info = {**info, 'embedding_2d': emb[:n]}
    return info


def build_feature_umap_figure(
    metric: str,
    dataset: str,
    model_key: str,
    *,
    hide_filtered_garbage: bool = False,
) -> tuple[go.Figure, dict[str, object]]:
    """Build a UMAP figure focused on SAE features (decoder atoms / feature atoms).

    Returns a (figure, info) pair where `info` contains keys used by the rest
    of the code (including `context`, `feature_ids`, `unique_categories`, and
    cache-related fields returned by the UMAP computation).
    """
    context = load_umap_context(metric, dataset, model_key, use_reference_delta=False)
    _atoms, aligned_feature_ids = _resolve_feature_atoms_cached(context.metric, context.model_key, dataset)
    aligned_feature_ids = list(aligned_feature_ids)
    info = get_or_compute_feature_umap(context.metric, context.model_key, dataset, context.umap_cache_dir)
    emb = np.asarray(info['embedding_2d'])
    n_points = min(int(emb.shape[0]), len(aligned_feature_ids))
    emb = emb[:n_points]
    aligned_feature_ids = aligned_feature_ids[:n_points]

    mean_feats, std_feats, nonzero_frac = _feature_stats_for_ids(context, aligned_feature_ids)
    n_points = min(n_points, len(mean_feats))
    emb = emb[:n_points]
    aligned_feature_ids = aligned_feature_ids[:n_points]
    mean_feats = mean_feats[:n_points]
    std_feats = std_feats[:n_points]
    nonzero_frac = nonzero_frac[:n_points]

    customdata = [
        [int(fid), float(m), float(s), float(nz)]
        for fid, m, s, nz in zip(aligned_feature_ids, mean_feats, std_feats, nonzero_frac)
    ]
    hovertext = [
        f"feature_id={d[0]} | mean={d[1]:.6f} | std={d[2]:.6f} | nonzero_frac={d[3]:.3f}"
        for d in customdata
    ]
    sizes = _feature_marker_sizes(mean_feats)

    corr_labels = _feature_top_corr_labels(
        context,
        source='group',
        feature_ids=aligned_feature_ids,
    )
    if len(corr_labels) != n_points:
        corr_labels = np.asarray(corr_labels[:n_points], dtype=object)
    legendonly_categories = (
        FEATURE_UMAP_DEFAULT_LEGENDONLY_CATEGORIES if hide_filtered_garbage else frozenset()
    )
    fig, unique_cats = build_umap_figure(
        emb,
        corr_labels,
        title='UMAP - SAE features',
        selected_category=None,
        customdata=customdata,
        hovertext=hovertext,
        marker_sizes=sizes,
        legendonly_categories=legendonly_categories,
    )
    result = {
        **info,
        'selected_category': None,
        'context': context,
        'feature_ids': aligned_feature_ids,
        'feature_corr_source': 'group',
        'unique_categories': unique_cats,
    }
    return fig, result


@lru_cache(maxsize=32)
def activation_feature_id_set(metric: str, dataset: str, model_key: str) -> frozenset[int]:
    context = load_umap_context(metric, dataset, model_key, use_reference_delta=False)
    return global_id_set(context.features.column_feature_ids)


def feature_in_activation_cache(metric: str, dataset: str, model_key: str, feature_id: int) -> bool:
    return int(feature_id) in activation_feature_id_set(metric, dataset, model_key)


def build_images_umap(
    metric: str,
    model_key: str,
    dataset: str,
    aggregation_mode: str,
    color_mode: str = DEFAULT_COLOR_MODE,
    selected_category: str | None = None,
) -> tuple[go.Figure, dict[str, object]]:
    """UMAP over images; pass ``UMAP_DATASET`` for ``dataset`` at call sites."""
    aggregation_mode = str(aggregation_mode)
    context = load_umap_context(metric, dataset, model_key)
    color_mode = str(color_mode or DEFAULT_COLOR_MODE)
    if color_mode == FEATURE_COLOR_MODE:
        color_mode = DEFAULT_COLOR_MODE
    info = get_or_compute_umap(context, aggregation_mode)
    emb = info['embedding_2d']
    labels = _labels_for_color_mode(context, color_mode)
    selected = None if selected_category in {None, ''} else str(selected_category)

    fig, unique_cats = build_umap_figure(
        emb,
        labels,
        title='UMAP SAE vector',
        selected_category=selected,
    )
    if selected is not None and selected not in unique_cats:
        selected = None

    result = {
        **info,
        'selected_category': selected,
        'context': context,
        'feature_ids': None,
        'unique_categories': unique_cats,
    }
    return fig, result


def build_features_umap(
    metric: str,
    model_key: str,
    dataset: str,
    aggregation_mode: str,
    *,
    hide_filtered_garbage: bool = False,
) -> tuple[go.Figure, dict[str, object]]:
    """UMAP over SAE features; pass ``UMAP_DATASET`` for ``dataset`` at call sites."""
    del aggregation_mode  # shared preload signature with images UMAP
    return build_feature_umap_figure(
        metric,
        dataset,
        model_key,
        hide_filtered_garbage=hide_filtered_garbage,
    )


def build_umap_figure_for_model(
    metric: str,
    dataset: str,
    model_key: str,
    aggregation_mode: str,
    color_mode: str = DEFAULT_COLOR_MODE,
    selected_category: str | None = None,
    umap_mode: str = 'images',
    hide_filtered_garbage: bool = False,
) -> tuple[go.Figure, dict[str, object]]:
    umap_mode = str(umap_mode or 'images')
    if umap_mode == 'features':
        return build_features_umap(
            metric,
            model_key,
            dataset,
            aggregation_mode,
            hide_filtered_garbage=hide_filtered_garbage,
        )
    return build_images_umap(
        metric,
        model_key,
        dataset,
        aggregation_mode,
        color_mode=color_mode,
        selected_category=selected_category,
    )


def make_hover_thumb_b64(context: UmapContext, img_idx: int) -> str | None:
    kadid_ds = context.kadid_ds
    if kadid_ds is None:
        kadid_ds = _kadid_dataset_for_context(context)
    if kadid_ds is None:
        return None
    kadid_idx = int(img_idx)
    if context.kadid_image_idx is not None and 0 <= img_idx < context.kadid_image_idx.shape[0]:
        kadid_idx = int(context.kadid_image_idx[img_idx])
    thumb_fn = partial(_make_thumb_b64, kadid_ds=kadid_ds, size=THUMB_SIZE)
    return thumb_fn(kadid_idx)


def format_feature_umap_status(info: dict[str, object], color_mode: str) -> str:
    corr_source = str(info.get('feature_corr_source', DEFAULT_FEATURE_CORR_SOURCE))
    return f'features=decoder_atoms | color=corr({corr_source}) | X={info.get("x_shape")}'


def format_image_color_mode(color_mode: str) -> str:
    key = str(color_mode or DEFAULT_COLOR_MODE)
    return IMAGE_COLOR_MODE_LABELS.get(key, key)


def format_aggregation_mode(aggregation_mode: str) -> str:
    key = str(aggregation_mode or DEFAULT_AGGREGATION_MODE)
    return AGGREGATION_MODE_LABELS.get(key, key)


def format_umap_status(info: dict[str, object], aggregation_mode: str, color_mode: str) -> str:
    selected_category = info.get('selected_category')
    context = info.get('context')
    feature_mode = 'delta(ref)' if getattr(context, 'use_reference_delta', False) else 'raw'
    aggregation_label = format_aggregation_mode(aggregation_mode)
    color_label = format_image_color_mode(color_mode)
    status = (
        f'mode={feature_mode} | aggregation={aggregation_label} | color={color_label} | '
        f'X={info.get("x_shape")}'
    )
    if selected_category is not None:
        status += f' | filter={selected_category}'
    else:
        status += ' | click a point to filter'
    return status
