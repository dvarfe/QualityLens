"""Concrete distortion metric classes delegating to legacy functions."""

from __future__ import annotations

from typing import List, Optional

import pandas as pd

from analysis.metrics.base import BaseDistortionMetric, DistortionMetricInputs
from analysis.metrics.correlations import compute_distortion_correlations
from analysis.metrics.mutual_information import compute_distortion_mutual_information
from analysis.metrics.precision_recall import (
    compute_distortion_precision,
    compute_distortion_recall,
)
from analysis.metrics.roc_auc import compute_distortion_roc_auc


class CorrelationMetric(BaseDistortionMetric):
    name = "correlation"

    def compute(self, inputs: DistortionMetricInputs, **kwargs) -> pd.DataFrame:
        return compute_distortion_correlations(
            inputs.meta,
            inputs.features,
            group_col=inputs.group_col,
            global_feature_ids=kwargs.get("global_feature_ids"),
            binarize=inputs.binarize,
            level=inputs.level,
            cache_path=inputs.cache_path,
        )


class MutualInformationMetric(BaseDistortionMetric):
    name = "mutual_information"

    def compute(self, inputs: DistortionMetricInputs, **kwargs) -> pd.DataFrame:
        return compute_distortion_mutual_information(
            inputs.meta,
            inputs.features,
            group_col=inputs.group_col,
            global_feature_ids=kwargs.get("global_feature_ids"),
            binarize=inputs.binarize,
            level=inputs.level,
            n_bins=kwargs.get("n_bins", inputs.extra.get("n_bins", 16)),
            feature_chunk_size=kwargs.get(
                "feature_chunk_size", inputs.extra.get("feature_chunk_size", 512)
            ),
            show_progress_bars=kwargs.get(
                "show_progress_bars", inputs.extra.get("show_progress_bars", True)
            ),
            cache_path=inputs.cache_path,
        )


class RocAucMetric(BaseDistortionMetric):
    name = "roc_auc"

    def compute(self, inputs: DistortionMetricInputs, **kwargs) -> pd.DataFrame:
        return compute_distortion_roc_auc(
            inputs.meta,
            inputs.features,
            group_col=inputs.group_col,
            global_feature_ids=kwargs.get("global_feature_ids"),
            binarize=inputs.binarize,
            level=inputs.level,
            cache_path=inputs.cache_path,
        )


class PrecisionMetric(BaseDistortionMetric):
    name = "precision"

    def compute(self, inputs: DistortionMetricInputs, **kwargs) -> pd.DataFrame:
        return compute_distortion_precision(
            inputs.meta,
            inputs.features,
            group_col=inputs.group_col,
            global_feature_ids=kwargs.get("global_feature_ids"),
            binarize=inputs.binarize,
            level=inputs.level,
            cache_path=inputs.cache_path,
        )


class RecallMetric(BaseDistortionMetric):
    name = "recall"

    def compute(self, inputs: DistortionMetricInputs, **kwargs) -> pd.DataFrame:
        return compute_distortion_recall(
            inputs.meta,
            inputs.features,
            group_col=inputs.group_col,
            global_feature_ids=kwargs.get("global_feature_ids"),
            binarize=inputs.binarize,
            level=inputs.level,
            cache_path=inputs.cache_path,
        )


METRIC_REGISTRY: dict[str, BaseDistortionMetric] = {
    "correlation": CorrelationMetric(),
    "corr": CorrelationMetric(),
    "mutual_information": MutualInformationMetric(),
    "mi": MutualInformationMetric(),
    "roc_auc": RocAucMetric(),
    "auc": RocAucMetric(),
    "precision": PrecisionMetric(),
    "recall": RecallMetric(),
}


def get_distortion_metric(name: str) -> BaseDistortionMetric:
    key = name.lower()
    if key not in METRIC_REGISTRY:
        raise KeyError(
            f"Unknown distortion metric={name!r}; expected one of {list(METRIC_REGISTRY)}"
        )
    return METRIC_REGISTRY[key]


_METRIC_CACHE_PREFIX = {
    'correlation': 'corr',
    'corr': 'corr',
    'mutual_information': 'mi',
    'mi': 'mi',
    'roc_auc': 'auc',
    'auc': 'auc',
    'precision': 'precision',
    'recall': 'recall',
}

_METRIC_VIZ_TYPE = {
    'correlation': 'correlation',
    'corr': 'correlation',
    'mutual_information': 'mutual_information',
    'mi': 'mutual_information',
    'roc_auc': 'custom',
    'auc': 'custom',
    'precision': 'custom',
    'recall': 'custom',
}


def resolve_metric_cache_path(cache_paths, metric_name: str, group_col: str, level: str) -> str | None:
    """Map (metric, group_col, level) to a ``DatasetCachePaths`` attribute."""
    prefix = _METRIC_CACHE_PREFIX.get(str(metric_name).lower())
    if prefix is None:
        return None
    group_part = 'group' if str(group_col) == 'dist_group' else 'type'
    if str(level) == 'patch':
        attr = f'{prefix}_{group_part}_patch_cache_path'
    else:
        attr = f'{prefix}_{group_part}_cache_path'
    return getattr(cache_paths, attr, None)


def metric_viz_type(metric_name: str) -> str:
    """``plot_similarity_heatmap`` metric_type for a registry metric name."""
    return _METRIC_VIZ_TYPE.get(str(metric_name).lower(), 'custom')
