"""CSR activations with global SAE id per column: ``FeatureMatrix``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.sparse as sp


def global_to_column(column_feature_ids: Sequence[int], global_feature_id: int) -> int | None:
    try:
        return column_feature_ids.index(int(global_feature_id))
    except ValueError:
        return None


def column_for_global(column_feature_ids: Sequence[int], global_feature_id: int) -> int:
    col = global_to_column(column_feature_ids, global_feature_id)
    if col is None:
        raise KeyError(
            f'Global feature id {int(global_feature_id)!r} is not in column_feature_ids'
        )
    return col


def global_id_set(column_feature_ids: Sequence[int]) -> frozenset[int]:
    return frozenset(int(fid) for fid in column_feature_ids)


@dataclass(frozen=True)
class FeatureMatrix:
    """Sparse activations; ``column_feature_ids[col]`` is the global SAE id for column ``col``."""

    codes: sp.csr_matrix
    column_feature_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        n_cols = int(self.codes.shape[1])
        if len(self.column_feature_ids) != n_cols:
            raise ValueError(
                f'column_feature_ids length ({len(self.column_feature_ids)}) '
                f'must match codes.shape[1] ({n_cols})'
            )

    @classmethod
    def from_codes(
        cls,
        codes: sp.csr_matrix,
        column_feature_ids: Sequence[int] | None = None,
    ) -> FeatureMatrix:
        if column_feature_ids is None:
            labels = tuple(range(int(codes.shape[1])))
        else:
            labels = tuple(int(fid) for fid in column_feature_ids)
        return cls(codes=codes, column_feature_ids=labels)

    @property
    def n_features(self) -> int:
        return len(self.column_feature_ids)

    def column_for(self, global_feature_id: int) -> int:
        return column_for_global(self.column_feature_ids, global_feature_id)

    def global_to_column(self, global_feature_id: int) -> int | None:
        return global_to_column(self.column_feature_ids, global_feature_id)

    def global_id_set(self) -> frozenset[int]:
        return global_id_set(self.column_feature_ids)

    def subset(self, global_feature_ids: Sequence[int] | None = None) -> FeatureMatrix:
        """Keep only the given global ids (order preserved). ``None`` = all columns."""
        if global_feature_ids is None:
            return self
        cols: list[int] = []
        labels: list[int] = []
        for gid in global_feature_ids:
            col = column_for_global(self.column_feature_ids, int(gid))
            cols.append(col)
            labels.append(int(gid))
        return FeatureMatrix(
            codes=self.codes[:, cols],
            column_feature_ids=tuple(labels),
        )

    def slice_columns(self, column_indices: Sequence[int]) -> FeatureMatrix:
        """Slice by matrix column index; global ids follow the selected columns."""
        idx = [int(i) for i in column_indices]
        return FeatureMatrix(
            codes=self.codes[:, idx],
            column_feature_ids=tuple(self.column_feature_ids[i] for i in idx),
        )

    def with_row_mask(self, mask) -> FeatureMatrix:
        """Return a view with rows filtered (e.g. one distortion group)."""
        return FeatureMatrix(
            codes=self.codes[mask],
            column_feature_ids=self.column_feature_ids,
        )


def active_global_feature_ids(features: FeatureMatrix) -> frozenset[int]:
    """Global feature ids with at least one non-zero activation in ``features.codes``."""
    nnz = np.asarray(features.codes.getnnz(axis=0)).ravel()
    active_cols = np.flatnonzero(nnz > 0)
    return frozenset(int(features.column_feature_ids[int(col)]) for col in active_cols)


def columns_for_global_subset(
    column_feature_ids: Sequence[int],
    global_feature_ids: Sequence[int] | None = None,
) -> tuple[list[int] | None, list[int]]:
    """Deprecated: use ``FeatureMatrix.subset``."""
    col_ids = [int(fid) for fid in column_feature_ids]
    if global_feature_ids is None:
        return None, col_ids
    cols: list[int] = []
    names: list[int] = []
    for gid in global_feature_ids:
        col = column_for_global(col_ids, int(gid))
        cols.append(col)
        names.append(int(gid))
    return cols, names
