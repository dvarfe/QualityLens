from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, Mapping, Optional

import numpy as np
import pandas as pd
import umap

_UMAP_CACHE: Dict[Hashable, Dict[str, Any]] = {}

UMAP_IMAGE_LIMIT = 1000
UMAP_IMAGE_RANDOM_STATE = 42


def select_random_image_indices(
    max_images: int,
    *,
    limit: int = UMAP_IMAGE_LIMIT,
    random_state: int = UMAP_IMAGE_RANDOM_STATE,
) -> np.ndarray:
    """Pick up to ``limit`` random unique image_idx values from ``[0, max_images)``."""
    max_images = int(max_images)
    n_pick = min(int(limit), max_images)
    if n_pick <= 0:
        raise ValueError(f'max_images must be positive, got {max_images}')
    rng = np.random.default_rng(int(random_state))
    return np.sort(rng.choice(np.arange(max_images), size=n_pick, replace=False)).astype(np.int32)


def build_kadid_index_lookup(meta_df: pd.DataFrame, kadid_ds: Any, n_images_used: int) -> np.ndarray:
    """Map dense UMAP image index (0..n-1) to ``Kadid10kDataset`` positional index."""
    lookup = np.arange(n_images_used, dtype=np.int32)
    if kadid_ds is None:
        return lookup

    first_rows = meta_df.groupby('image_idx', sort=True).first()
    kadid_paths = [str(p) for p in kadid_ds.images]
    path_to_idx = {p: i for i, p in enumerate(kadid_paths)}
    base_to_idx = {os.path.basename(p): i for i, p in enumerate(kadid_paths)}

    for dense_i in range(n_images_used):
        row = first_rows.iloc[dense_i]
        kadid_idx = None
        for col in ('distorted_img_path', 'image_path', 'original_img_path'):
            if col not in row.index:
                continue
            val = row[col]
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            path = str(val)
            kadid_idx = path_to_idx.get(path)
            if kadid_idx is None and not Path(path).is_absolute():
                kadid_idx = path_to_idx.get(str(kadid_ds.root / Path(path)))
            if kadid_idx is None:
                kadid_idx = base_to_idx.get(os.path.basename(path))
            if kadid_idx is not None:
                break
        if kadid_idx is not None:
            lookup[dense_i] = int(kadid_idx)
    return lookup


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _sanitize_cache_id(cache_id: str) -> str:
    safe = re.sub(r'[^\w.\-]+', '_', str(cache_id).strip())
    return safe or 'umap'


def build_umap_cache_key(
    *,
    cache_id: str,
    umap_params: Mapping[str, object],
    signature: Mapping[str, object] | None = None,
    x_shape: tuple[int, ...] | None = None,
) -> str:
    """Build a stable short hash for a UMAP embedding cache entry."""
    payload: dict[str, object] = {
        'cache_id': str(cache_id),
        'umap_params': dict(umap_params),
    }
    if signature is not None:
        payload['signature'] = dict(signature)
    if x_shape is not None:
        payload['x_shape'] = tuple(int(v) for v in x_shape)
    raw = json.dumps(payload, sort_keys=True, default=_json_default).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:8]


def resolve_umap_cache_path(cache_dir: str | Path, cache_id: str, cache_key: str) -> Path:
    """Resolve on-disk cache path for one UMAP embedding."""
    safe_id = _sanitize_cache_id(cache_id)
    return Path(cache_dir) / f'{safe_id}_{cache_key}.npz'


def _load_umap_from_disk(cache_path: Path) -> Dict[str, Any] | None:
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            embedding_2d = np.asarray(data['embedding_2d'], dtype=np.float32)
            seconds = float(np.asarray(data['seconds']).item())
            x_shape = tuple(int(v) for v in np.asarray(data['x_shape']).tolist())
        return {
            'embedding_2d': embedding_2d,
            'seconds': seconds,
            'x_shape': x_shape,
        }
    except Exception as exc:
        print(f'[cache][umap] invalid cache {cache_path}: {exc}. Recomputing...')
        return None


def _save_umap_to_disk(cache_path: Path, result: Mapping[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embedding_2d=np.asarray(result['embedding_2d'], dtype=np.float32),
        seconds=np.float64(result.get('seconds', 0.0)),
        x_shape=np.asarray(result['x_shape'], dtype=np.int64),
    )
    # print(f'[cache][umap] saved: {cache_path}')


def _resolve_disk_cache_path(
    *,
    cache_dir: str | Path,
    cache_id: str,
    umap_params: Mapping[str, object],
    signature: Mapping[str, object] | None,
    x_shape: tuple[int, ...] | None,
) -> Path:
    cache_key = build_umap_cache_key(
        cache_id=cache_id,
        umap_params=umap_params,
        signature=signature,
        x_shape=x_shape,
    )
    return resolve_umap_cache_path(cache_dir, cache_id, cache_key)


def compute_umap_from_features(features: np.ndarray, umap_params: Dict) -> Dict[str, Any]:
    """Compute a 2D UMAP embedding for the given feature matrix.

    Returns a dict with keys: 'embedding_2d', 'seconds'.
    """
    if umap is None:
        raise RuntimeError("umap package is not available")

    t0 = time.perf_counter()
    reducer = umap.UMAP(**umap_params, verbose=False)
    embedding_2d = reducer.fit_transform(features)
    dt = time.perf_counter() - t0

    return {"embedding_2d": embedding_2d.astype(np.float32), "seconds": float(dt)}


def get_or_compute_umap_with_builder(
    build_features_fn: Callable[[], np.ndarray],
    umap_params: Dict,
    *,
    cache_id: str,
    cache_signature: Mapping[str, object],
    cache: Optional[Dict[Hashable, Dict[str, Any]]] = None,
    cache_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Get or compute UMAP embedding using a builder function to produce features.

    - ``build_features_fn``: zero-arg callable that returns a np.ndarray of shape (n_samples, n_features).
    - ``umap_params``: parameters passed to ``umap.UMAP``.
    - ``cache_id``: stable logical id used in cache filenames.
    - ``cache_signature``: data fingerprint for cache lookup (paired with ``umap_params`` via
      :func:`build_umap_cache_key` for both in-memory and on-disk cache).
    - ``cache``: optional dict to use for caching; if None, module-level cache is used.
    - ``cache_dir``: optional directory for on-disk NPZ cache.

    Returns a dict with embedding and timing and other meta fields. Adds 'cache_hit' flag.
    """
    key = build_umap_cache_key(
        cache_id=str(cache_id),
        umap_params=umap_params,
        signature=cache_signature,
    )
    resolved_cache_id = _sanitize_cache_id(cache_id)

    cache = _UMAP_CACHE if cache is None else cache
    if key in cache:
        cached = dict(cache[key])
        cached["cache_hit"] = True
        return cached

    if cache_dir is not None:
        disk_cache_path = _resolve_disk_cache_path(
            cache_dir=cache_dir,
            cache_id=resolved_cache_id,
            umap_params=umap_params,
            signature=cache_signature,
            x_shape=None,
        )
        loaded = _load_umap_from_disk(disk_cache_path)
        if loaded is not None:
            # print(f'[cache][umap] hit: {disk_cache_path}')
            result = {**loaded, "cache_hit": True, "disk_cache_hit": True}
            cache[key] = dict(result)
            return result

    features = build_features_fn()
    x_shape = tuple(features.shape)

    if cache_dir is not None:
        disk_cache_path = _resolve_disk_cache_path(
            cache_dir=cache_dir,
            cache_id=resolved_cache_id,
            umap_params=umap_params,
            signature=cache_signature,
            x_shape=None,
        )
        loaded = _load_umap_from_disk(disk_cache_path)
        if loaded is not None:
            # print(f'[cache][umap] hit: {disk_cache_path}')
            result = {**loaded, "x_shape": x_shape, "cache_hit": True, "disk_cache_hit": True}
            cache[key] = dict(result)
            return result
    else:
        disk_cache_path = None

    info = compute_umap_from_features(features, umap_params)
    result = {**info, "x_shape": x_shape, "cache_hit": False, "disk_cache_hit": False}
    cache[key] = dict(result)

    if cache_dir is not None and disk_cache_path is not None:
        try:
            _save_umap_to_disk(disk_cache_path, result)
        except Exception as exc:
            print(f'[cache][umap] failed to save {disk_cache_path}: {exc}')

    return result


def save_cache(path: str, cache: Optional[Dict[Hashable, Dict[str, Any]]] = None) -> None:
    """Save in-memory cache to disk using pickle."""
    cache = _UMAP_CACHE if cache is None else cache
    with open(path, "wb") as f:
        pickle.dump(cache, f)


def load_cache(path: str) -> Dict[Hashable, Dict[str, Any]]:
    """Load in-memory cache from disk (returns the cache dict)."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise ValueError("Cache file does not contain a dict")
    return data


def clear_cache(cache: Optional[Dict[Hashable, Dict[str, Any]]] = None) -> None:
    cache = _UMAP_CACHE if cache is None else cache
    cache.clear()
