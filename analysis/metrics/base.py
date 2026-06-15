"""Base classes and registry for post-training distortion metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd

from analysis.features.feature_indexing import FeatureMatrix


@dataclass(frozen=True)
class DistortionMetricInputs:
    """Standard inputs for distortion analysis metrics."""

    meta: pd.DataFrame
    features: FeatureMatrix
    group_col: str = "dist_group"
    level: str = "image"
    binarize: bool = False
    cache_path: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseDistortionMetric(ABC):
    """Common interface for SAE feature ↔ distortion metrics."""

    name: str

    @abstractmethod
    def compute(self, inputs: DistortionMetricInputs, **kwargs) -> pd.DataFrame:
        """Compute metric table."""

    def __call__(self, inputs: DistortionMetricInputs, **kwargs) -> pd.DataFrame:
        return self.compute(inputs, **kwargs)
