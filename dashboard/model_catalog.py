from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from functools import lru_cache
import pandas as pd
import scipy.sparse as sp

from analysis.cache_utils import load_cache, zero_codes_outside_activation_steps
from analysis.config import (
    SUPPORTED_DATASETS,
    DatasetCachePaths,
    build_dataset_cache_paths,
    load_sae_vis_config,
)
from analysis.features.feature_filters import (
    build_filter,
)
from analysis.features.feature_indexing import FeatureMatrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_STORAGE = PROJECT_ROOT / "logs"
MODEL_FAMILIES = ("ARNIQA", "MANIQA", "LIQE")
METRIC_DESCRIPTIONS: dict[str, tuple[str, ...]] = {
    "MANIQA": (
        "No-reference IQA with two Swin Transformer stages: stage 1 (768-d) and stage 2 (384-d). "
        "Each stage has 2 BasicLayers (indices 0–1).",
        "In the model list, swin is the Swin stage (1 or 2) and layer is the BasicLayer index within that stage.",
        "sparsity is the validation mean count of active SAE features per image (higher = less sparse).",
    ),
    "ARNIQA": (
        "No-reference CNN-based IQA with a 9-block encoder (layer indices 0–8).",
        "In the model list, layer is the encoder block where SAE activations were extracted.",
        "sparsity is the validation mean count of active SAE features per image (higher = less sparse).",
    ),
    "LIQE": (
        "CLIP-based, language-guided no-reference IQA. "
        "The vision transformer has 12 residual blocks (indices 0–11).",
        "In the model list, layer is the ViT block used for the sparse autoencoder.",
        "sparsity is the validation mean count of active SAE features per image (higher = less sparse).",
    ),
}
_FAMILY_ROOT_CANDIDATES = {
    "MANIQA": ("maniqa_logs", "MANIQA_logs", "maniqa"),
    "ARNIQA": ("arniqa_logs", "ARNIQA_logs", "arniqa"),
    "LIQE": ("liqe_logs", "LIQE_logs", "liqe"),
}

_MODEL_DIR_PATTERN = re.compile(
    r"^(?P<family>[A-Z]+)"
    r"(?:_sw(?P<swin_num>\d+))?"
    r"_layer(?P<layer_num>\d+)"
    r"_lambda(?P<lambda_token>[^_]+)"
    r"_scale(?P<scale_token>[^_]+)"
    r"_exp(?P<experiment_num>\d+)$"
)


@dataclass(frozen=True)
class ModelRecord:
    family: str
    model_name: str
    model_path: str
    checkpoint_path: str
    experiment_num: int
    layer_num: int | None
    lambda_token: str | None
    scale_token: str | None
    swin_num: int | None
    l0_loss: float | None
    hyperparams: dict[str, Any]

    @property
    def model_key(self) -> str:
        return str(self.model_name)


@dataclass(frozen=True)
class SelectorCacheSummary:
    selector_name: str
    cache_path: Path
    max_value: float | None
    mean_value: float | None
    variance_value: float | None
    min_value: float | None


@dataclass(frozen=True)
class FilteredActivationCache:
    meta_df: pd.DataFrame
    features: 'FeatureMatrix'
    activation_steps_csr: sp.csr_matrix
    feature_filter_summary: list[dict[str, Any]]
    cache_base_path: Path
    feature_filter_cache_dir: Path


# Programmatic default prefixes to exclude when summarizing selector caches.
# Modify at runtime with `set_selector_hide_prefixes()`.
DEFAULT_SELECTOR_HIDE_PREFIXES: list[str] = ['paired_delta',
                                            'mi',
                                            'corr_type',
                                            'auc_type',
                                            'iou_type']

def set_selector_hide_prefixes(prefixes: list[str]) -> None:
    """Set global default prefixes to exclude when summarizing selector caches.

    Example:
        set_selector_hide_prefixes(['paired_delta'])
    """
    global DEFAULT_SELECTOR_HIDE_PREFIXES
    DEFAULT_SELECTOR_HIDE_PREFIXES = [p for p in prefixes if p]


def discover_supported_datasets() -> list[str]:
    return list(SUPPORTED_DATASETS)


# Dashboard home-page dataset selector: show "QGround", load SRGround caches/data.
DASHBOARD_DATASET_OPTIONS: tuple[tuple[str, str], ...] = (("QGround", "SRGround"), ('local_kadid', 'local_kadid'))


def discover_dashboard_dataset_options() -> list[dict[str, str]]:
    return [{"label": label, "value": value} for label, value in DASHBOARD_DATASET_OPTIONS]


def discover_dashboard_datasets() -> list[str]:
    return [value for _label, value in DASHBOARD_DATASET_OPTIONS]


def dashboard_dataset_label(dataset: str | None) -> str:
    if dataset is None:
        return ""
    for label, value in DASHBOARD_DATASET_OPTIONS:
        if value == dataset:
            return label
    return str(dataset)


def get_model_storage_root() -> Path:
    return Path(os.environ.get("MODEL_STORAGE", str(DEFAULT_MODEL_STORAGE)))


def _family_root_candidates(model_storage: Path, family: str) -> Iterable[Path]:
    yield model_storage / f"{family.lower()}_logs"
    yield model_storage / f"{family}_logs"
    yield model_storage / family.lower()
    yield model_storage / family


def resolve_family_root(family: str, model_storage: Path | None = None) -> Path:
    storage_root = Path(model_storage or get_model_storage_root())
    for candidate in _family_root_candidates(storage_root, family):
        if candidate.exists() and candidate.is_dir():
            return candidate
    return storage_root / f"{family.lower()}_logs"


def _parse_scalar(value: str) -> Any:
    text = value.strip()
    if not text:
        return ""

    lower = text.lower()
    if lower in {"none", "null"}:
        return None
    if lower in {"true", "false"}:
        return lower == "true"

    if text.startswith(("[", "(", "{")) and text.endswith(("]", ")", "}")):
        try:
            return ast.literal_eval(text)
        except Exception:
            return text

    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


@lru_cache(maxsize=512)
def parse_hyperparams_file(hyperparams_path: Path) -> dict[str, Any]:
    if not hyperparams_path.exists():
        return {}

    parsed: dict[str, Any] = {}
    for raw_line in hyperparams_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line == "---":
            continue
        if line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parsed[key.strip()] = _parse_scalar(value)
    return parsed


def _layer_size_from_hyperparams(hyperparams: Mapping[str, Any]) -> Any:
    for key in ("sae_input_dim", "input_dim"):
        value = hyperparams.get(key)
        if value not in (None, ""):
            return value
    return None


def _sae_inner_dim_from_hyperparams(hyperparams: Mapping[str, Any]) -> Any:
    for key in ("sae_inner_dim", "inner_dim"):
        value = hyperparams.get(key)
        if value not in (None, ""):
            return value
    return None


def _merge_sae_config_hyperparams(model_dir: Path, hyperparams: dict[str, Any]) -> dict[str, Any]:
    """Fill missing SAE size fields from sae_config.json next to checkpoints."""
    config_path = model_dir / "sae_config.json"
    if not config_path.exists():
        return hyperparams

    try:
        sae_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return hyperparams

    if not isinstance(sae_config, dict):
        return hyperparams

    merged = dict(hyperparams)
    if _layer_size_from_hyperparams(merged) is None:
        layer_size = _layer_size_from_hyperparams(sae_config)
        if layer_size is not None:
            merged["sae_input_dim"] = layer_size

    if _sae_inner_dim_from_hyperparams(merged) is None:
        inner_dim = _sae_inner_dim_from_hyperparams(sae_config)
        if inner_dim is not None:
            merged["inner_dim"] = inner_dim

    return merged


def _parse_model_dir_name(model_dir: Path) -> dict[str, Any]:
    match = _MODEL_DIR_PATTERN.match(model_dir.name)
    if not match:
        return {"family": None, "experiment_num": None, "layer_num": None, "lambda_token": None, "scale_token": None, "swin_num": None}

    data = match.groupdict()
    return {
        "family": data["family"],
        "experiment_num": int(data["experiment_num"]),
        "layer_num": int(data["layer_num"]),
        "lambda_token": data["lambda_token"],
        "scale_token": data["scale_token"],
        "swin_num": int(data["swin_num"]) if data.get("swin_num") else None,
    }


def _summarize_hyperparams(parsed: Mapping[str, Any]) -> str:
    interesting_keys = (
        "layer_num",
        "swin_num",
        "liqe_variant",
        "lambda_param",
        "scaling_factor",
        "n_epochs",
        "sae_type",
    )
    parts: list[str] = []
    for key in interesting_keys:
        if key in parsed and parsed[key] not in (None, ""):
            parts.append(f"{key}={parsed[key]}")

    if "l0_loss" in parsed and parsed["l0_loss"] not in (None, ""):
        try:
            parts.append(f"l0_loss={float(parsed['l0_loss']):.3f}")
        except (TypeError, ValueError):
            parts.append(f"l0_loss={parsed['l0_loss']}")

    return "• ".join(parts) if parts else "no hyperparams.txt metadata"


def discover_models_for_metric(metric: str, model_storage: Path | None = None) -> list[ModelRecord]:
    metric_name = str(metric).strip().upper()

    if metric_name not in MODEL_FAMILIES:
        return []

    storage_root = Path(model_storage or get_model_storage_root())

    return list(
        _discover_models_for_metric_cached(metric_name, str(storage_root))
    )


def _latest_checkpoint_dir(model_root: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for entry in model_root.iterdir():
        if not entry.is_dir() or not entry.name.startswith('checkpoint-'):
            continue
        try:
            step = int(entry.name.removeprefix('checkpoint-'))
        except ValueError:
            continue
        candidates.append((step, entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


@lru_cache(maxsize=32)
def _discover_models_for_metric_cached(metric_name: str, storage_root_str: str) -> tuple[ModelRecord, ...]:
    storage_root = Path(storage_root_str)
    family_root = resolve_family_root(metric_name, model_storage=storage_root)

    if not family_root.exists():
        return ()

    records: list[ModelRecord] = []

    for model_dir in sorted(family_root.iterdir(), key=lambda p: p.name):
        if not model_dir.is_dir():
            continue

        parsed_name = _parse_model_dir_name(model_dir)
        if parsed_name["family"] not in {None, metric_name}:
            continue

        hyperparams = _merge_sae_config_hyperparams(
            model_dir,
            parse_hyperparams_file(model_dir / "logs" / "hyperparams.txt"),
        )
        l0_loss = hyperparams.get("l0_loss")

        try:
            l0_loss_value = float(l0_loss) if l0_loss is not None else None
        except Exception:
            l0_loss_value = None

        checkpoint_dir = _latest_checkpoint_dir(model_dir)
        if checkpoint_dir is None:
            continue

        records.append(
            ModelRecord(
                family=metric_name,
                model_name=str(model_dir.name),
                model_path=str(model_dir),
                checkpoint_path=str(checkpoint_dir.resolve()),
                experiment_num=int(parsed_name["experiment_num"] or -1),
                layer_num=parsed_name["layer_num"],
                lambda_token=parsed_name["lambda_token"],
                scale_token=parsed_name["scale_token"],
                swin_num=parsed_name["swin_num"],
                l0_loss=l0_loss_value,
                hyperparams=hyperparams,
            )
        )

    records.sort(key=lambda r: (r.experiment_num, r.model_name), reverse=True)

    return tuple(records) 

def get_model_record(
    metric: str,
    model_key: str,
    model_storage: Path | None = None,
) -> ModelRecord | None:
    return next(
        (
            record
            for record in discover_models_for_metric(metric, model_storage)
            if record.model_key == model_key
        ),
        None,
    )


def require_model_record(
    metric: str,
    model_key: str,
    model_storage: Path | None = None,
) -> ModelRecord:
    record = get_model_record(metric, model_key, model_storage)
    if record is None:
        raise FileNotFoundError(f'Model {model_key!r} not found for metric {metric!r}')
    return record


def build_model_option_label(record: ModelRecord) -> str:
    parts: list[str] = []
    if record.swin_num is not None:
        parts.append(f"swin {record.swin_num}")
    if record.layer_num is not None:
        parts.append(f"layer {record.layer_num}")

    hyperparams = record.hyperparams
    layer_size = _layer_size_from_hyperparams(hyperparams)
    if layer_size is not None:
        parts.append(f"layer_size {layer_size}")

    sae_inner_dim = _sae_inner_dim_from_hyperparams(hyperparams)
    if sae_inner_dim is not None:
        parts.append(f"sae_inner_dim {sae_inner_dim}")

    if record.l0_loss is not None:
        parts.append(f"sparsity {record.l0_loss:.1f}")
    return " • ".join(parts) if parts else record.model_key

def summarize_model_record(record: ModelRecord) -> str:
    params = _summarize_hyperparams(record.hyperparams)
    if "•" not in params:
        return params
    params_split = [part.strip() for part in params.split("•") if part.strip()]
    return "\n • ".join(params_split)


def checkpoint_cache_dir(checkpoint_path: str | Path) -> Path:
    return Path(checkpoint_path) / 'cache'


def checkpoint_dataset_cache_paths(checkpoint_path: str | Path, dataset: str) -> DatasetCachePaths:
    dataset_name = str(dataset).strip()
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f'Unsupported dataset={dataset_name!r}; expected one of {SUPPORTED_DATASETS}'
        )
    cache_dir = checkpoint_cache_dir(checkpoint_path)
    return build_dataset_cache_paths(str(cache_dir), SUPPORTED_DATASETS)[dataset_name]


def selector_cache_files_for_model(checkpoint_path: Path | str, dataset: str) -> dict[str, Path]:
    dataset_name = str(dataset).strip()
    if not dataset_name:
        return {}

    dataset_dir = checkpoint_cache_dir(checkpoint_path) / dataset_name
    if not dataset_dir.is_dir():
        return {}

    patch_only = dataset_name.lower() in ('local_kadid', 'srground')
    parquet_paths = sorted(dataset_dir.glob('*.parquet'))
    patch_stems = {path.stem for path in parquet_paths if '_patch' in path.stem}
    cache_files: dict[str, Path] = {}
    for parquet_path in parquet_paths:
        stem = parquet_path.stem
        if patch_only and '_patch' not in stem and f'{stem}_patch' in patch_stems:
            continue
        cache_files[stem] = parquet_path
    return cache_files


def summarize_selector_cache_file(cache_path: Path) -> tuple[float | None, float | None, float | None, float | None]:
    """Summarize a selector parquet table.

    Compute per-feature scores (column-wise max of absolute values) and then
    aggregate those per-feature scores across all features. Returns
    (max, mean, variance, min) computed over per-feature scores.
    """
    feature_table = load_selector_cache_feature_table(str(cache_path))
    if feature_table.empty:
        return None, None, None, None

    arr = feature_table["feature_score"].to_numpy(dtype=float, copy=False)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None, None, None, None

    return float(arr.max()), float(arr.mean()), float(arr.var()), float(arr.min())


@lru_cache(maxsize=256)
def load_selector_cache_feature_table(cache_path_str: str) -> pd.DataFrame:
    """Return ordered per-feature selector scores with their feature ids.

    The returned frame contains:
    - feature_id: integer feature identifier when it can be inferred, otherwise a positional fallback
    - feature_score: max absolute score for that feature column
    - feature_rank: 1-based rank after sorting by score descending, then feature id ascending
    """
    columns = ["feature_id", "feature_score", "feature_rank"]
    path = Path(cache_path_str)
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        table = pd.read_feather(path.with_suffix('.feather'))
    except Exception as e:
        table = pd.read_parquet(path)
    numeric = table.select_dtypes(include=["number"])
    if numeric.empty:
        return pd.DataFrame(columns=columns)

    scores = numeric.abs().max(axis=0)
    rows: list[dict[str, float | int]] = []
    for fallback_index, (column_name, score) in enumerate(scores.items()):
        try:
            feature_id = int(column_name)
        except (TypeError, ValueError):
            feature_id = int(fallback_index)
        rows.append({"feature_id": feature_id, "feature_score": float(score)})

    if not rows:
        return pd.DataFrame(columns=columns)

    feature_table = pd.DataFrame(rows)
    feature_table = feature_table.drop_duplicates(subset=["feature_id"], keep="first")
    feature_table = feature_table.sort_values(
        ["feature_score", "feature_id"],
        ascending=[False, True],
    ).reset_index(drop=True)
    feature_table["feature_rank"] = range(1, len(feature_table) + 1)
    return feature_table[columns]


def load_selector_cache_values(cache_path: Path) -> np.ndarray:
    """Return the per-feature scores used for selector histograms.

    Each value is the max absolute value for one numeric feature column.
    """
    feature_table = load_selector_cache_feature_table(str(cache_path))
    if feature_table.empty:
        return np.array([], dtype=float)

    values = feature_table["feature_score"].to_numpy(dtype=float, copy=False)
    return values[np.isfinite(values)]


def summarize_selector_cache(
    checkpoint_path: Path | str,
    dataset: str,
    exclude_prefixes: list[str] | None = None,
) -> list[SelectorCacheSummary]:
    if exclude_prefixes is None:
        exclude_prefixes = list(DEFAULT_SELECTOR_HIDE_PREFIXES)
    return _summarize_selector_cache_cached(str(checkpoint_path), dataset, tuple(exclude_prefixes))


@lru_cache(maxsize=256)
def _summarize_selector_cache_cached(
    checkpoint_path_str: str,
    dataset: str,
    exclude_prefixes: tuple[str, ...],
) -> tuple[SelectorCacheSummary, ...]:

    cache_files = selector_cache_files_for_model(checkpoint_path_str, dataset)

    summaries: list[SelectorCacheSummary] = []
    for selector_name in sorted(cache_files):
        if any(selector_name.startswith(p) for p in exclude_prefixes):
            continue

        cache_path = cache_files[selector_name]

        max_v, mean_v, var_v, min_v = summarize_selector_cache_file(cache_path)

        summaries.append(
            SelectorCacheSummary(
                selector_name=selector_name,
                cache_path=str(cache_path),  # <-- FIX
                max_value=max_v,
                mean_value=mean_v,
                variance_value=var_v,
                min_value=min_v,
            )
        )
    return tuple(summaries)


def format_selector_cache_summary(summaries: list[SelectorCacheSummary]) -> list[str]:
    if not summaries:
        return ["No selector cache files were found for this model."]

    lines = [
        "Available cache for selectors: "
        + ", ".join(summary.selector_name for summary in summaries)
    ]
    for summary in summaries:
        max_value = "n/a" if summary.max_value is None else f"{summary.max_value:.4f}"
        mean_value = "n/a" if summary.mean_value is None else f"{summary.mean_value:.4f}"
        variance_value = "n/a" if summary.variance_value is None else f"{summary.variance_value:.4f}"
        min_value = "n/a" if getattr(summary, 'min_value', None) is None else f"{summary.min_value:.4f}"
        lines.append(
            f"{summary.selector_name}: max={max_value}, mean={mean_value}, variance={variance_value}, min={min_value}"
        )
    return lines


def _acts_meta_path(acts_cache_path: Path) -> Path:
    stem = acts_cache_path.stem.removesuffix('.feather')
    return acts_cache_path.parent / f'{stem}_meta.feather'


@lru_cache(maxsize=1)
def _dashboard_default_params():
    return load_sae_vis_config()


def _filters_to_cache_key(requested_filters: list[dict]) -> str:
    return json.dumps(requested_filters, sort_keys=True, default=str)


def _activation_steps_cache_key(activation_steps_to_keep: Sequence[int]) -> str:
    return json.dumps([int(step) for step in activation_steps_to_keep])


def clear_activation_load_cache() -> None:
    """Drop in-process activation caches (e.g. after rebuilding cache files on disk)."""
    _load_and_filter_model_activations_cached.cache_clear()


@lru_cache(maxsize=32)
def _load_and_filter_model_activations_cached(
    checkpoint_path: str,
    dataset: str,
    filters_key: str,
    min_distortion_level: int,
    max_distortion_level: int,
    activation_steps_key: str,
) -> FilteredActivationCache:
    requested_filters = json.loads(filters_key)
    activation_steps_to_keep = [int(step) for step in json.loads(activation_steps_key)]
    return _load_and_filter_model_activations_impl(
        checkpoint_path,
        dataset,
        requested_filters=requested_filters,
        min_distortion_level=min_distortion_level,
        max_distortion_level=max_distortion_level,
        activation_steps_to_keep=activation_steps_to_keep,
    )


def load_and_filter_model_activations(
    checkpoint_path: Path | str,
    dataset: str,
    *,
    requested_filters: list[dict] | None = None,
    min_distortion_level: int | None = None,
    max_distortion_level: int | None = None,
    activation_steps_to_keep: Sequence[int] | None = None,
) -> FilteredActivationCache:
    default_cfg = _dashboard_default_params()
    filters = list(default_cfg.FEATURE_FILTERS if requested_filters is None else requested_filters)
    min_level = int(
        min_distortion_level
        if min_distortion_level is not None
        else default_cfg.KADID_MIN_DISTORTION_LEVEL
    )
    max_level = int(
        max_distortion_level
        if max_distortion_level is not None
        else default_cfg.KADID_MAX_DISTORTION_LEVEL
    )
    keep_steps = list(
        activation_steps_to_keep
        if activation_steps_to_keep is not None
        else default_cfg.ACTIVATION_STEPS_TO_KEEP
    )
    return _load_and_filter_model_activations_cached(
        str(Path(checkpoint_path).resolve()),
        str(dataset),
        _filters_to_cache_key(filters),
        min_level,
        max_level,
        _activation_steps_cache_key(keep_steps),
    )


def _load_and_filter_model_activations_impl(
    checkpoint_path: str,
    dataset: str,
    *,
    requested_filters: list[dict],
    min_distortion_level: int,
    max_distortion_level: int,
    activation_steps_to_keep: Sequence[int],
) -> FilteredActivationCache:
    cache_paths = checkpoint_dataset_cache_paths(checkpoint_path, dataset)
    acts_cache_path = Path(cache_paths.acts_cache_path)
    meta_path = _acts_meta_path(acts_cache_path)
    if not meta_path.exists():
        raise FileNotFoundError(f'Activation cache not found: {meta_path}')

    cache_base_path = acts_cache_path

    meta_df, codes_csr, activation_steps_csr = load_cache(
        str(cache_base_path),
        return_activation_steps=True,
        min_distortion_level=min_distortion_level,
        max_distortion_level=max_distortion_level
    )
    codes_csr = zero_codes_outside_activation_steps(
        codes_csr,
        activation_steps_csr,
        activation_steps_to_keep,
    )

    feature_filter_cache_dir = Path(cache_paths.cache_dir) / 'feature_filter_cache'
    feature_filter_summary: list[dict[str, Any]] = []

    if not requested_filters:
        return FilteredActivationCache(
            meta_df=meta_df,
            features=FeatureMatrix.from_codes(codes_csr),
            activation_steps_csr=activation_steps_csr,
            feature_filter_summary=feature_filter_summary,
            cache_base_path=cache_base_path,
            feature_filter_cache_dir=feature_filter_cache_dir,
        )

    features = FeatureMatrix.from_codes(codes_csr)
    filtered_steps_csr = activation_steps_csr

    for filter_spec in requested_filters:
        if not isinstance(filter_spec, dict):
            raise ValueError("Each filter must be a dict: {'name': str, 'params': dict}")

        filter_name = str(filter_spec.get('name', '')).strip()
        if not filter_name:
            raise ValueError("Filter config must include non-empty 'name'")

        raw_params = filter_spec.get('params', {})
        if raw_params is None:
            raw_params = {}
        if not isinstance(raw_params, dict):
            raise ValueError(f"Filter '{filter_name}': 'params' must be a dict")

        feature_filter = build_filter(filter_name, raw_params)
        feature_filter_context = {
            'meta_df': meta_df,
            'codes_csr': features.codes,
            'feature_ids': list(features.column_feature_ids),
            'feature_filter_cache_dir': str(feature_filter_cache_dir),
        }

        before_count = int(features.codes.shape[1])
        filtered_context = feature_filter.filter_dataset(feature_filter_context)
        after_count = int(filtered_context['codes_csr'].shape[1])
        features = FeatureMatrix(
            codes=filtered_context['codes_csr'],
            column_feature_ids=tuple(int(fid) for fid in filtered_context['feature_ids']),
        )

        filtered_feature_ids = filtered_context.get('filtered_feature_ids')
        if filtered_feature_ids is not None:
            filtered_steps_csr = filtered_steps_csr[:, filtered_feature_ids]

        feature_filter_summary.append(
            {
                'name': filter_name,
                'params': raw_params,
                'before': int(before_count),
                'after': int(after_count),
                'removed': int(before_count - after_count),
            }
        )

    return FilteredActivationCache(
        meta_df=meta_df,
        features=features,
        activation_steps_csr=filtered_steps_csr,
        feature_filter_summary=feature_filter_summary,
        cache_base_path=cache_base_path,
        feature_filter_cache_dir=feature_filter_cache_dir,
    )


@lru_cache(maxsize=256)
def summarize_feature_filter_cache(checkpoint_path: Path | str, dataset: str) -> list[str]:
    """Return human-readable summary lines for feature filtering.

    The model cache is loaded first, then configured feature filters are applied
    in the same order as the notebook pipeline. The returned lines are summary
    text only; the loaded activations are available through
    ``load_and_filter_model_activations()`` for downstream use.
    """
    try:
        filtered_cache = load_and_filter_model_activations(checkpoint_path, dataset)
    except Exception as exc:
        return [f'Feature filtering unavailable: {exc}']

    if not filtered_cache.feature_filter_summary:
        return ['Feature filtering disabled (cfg.FEATURE_FILTERS is empty).']

    return [
        f"{item['name']}: before={item['before']}, after={item['after']}, removed={item['removed']}"
        for item in filtered_cache.feature_filter_summary
    ]
