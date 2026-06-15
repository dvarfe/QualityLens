"""Feature filtering strategies applied before feature selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence

from tqdm import tqdm
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csc_matrix
from statsmodels.stats.multitest import multipletests


def _json_default(value: object) -> object:
    """JSON serializer for numpy/pandas scalar-like values."""
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _build_filter_cache_key(
    *,
    filter_name: str,
    params: Mapping[str, object],
    meta_df: pd.DataFrame,
    codes_shape: tuple[int, int],
    group_col: str,
) -> str:
    """Build a stable cache key for feature-filter indices."""
    if group_col not in meta_df.columns:
        group_signature = {'missing_group_col': group_col}
    else:
        counts = meta_df[group_col].value_counts(dropna=False)
        group_signature = {
            'group_counts': [(str(idx), int(cnt)) for idx, cnt in counts.items()],
        }

    payload = {
        'filter': filter_name,
        'params': dict(params),
        'n_samples': int(codes_shape[0]),
        'n_features': int(codes_shape[1]),
        'group_col': group_col,
        'meta_rows': int(meta_df.shape[0]),
        **group_signature,
    }
    raw = json.dumps(payload, sort_keys=True, default=_json_default).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:8]


def _resolve_filter_cache_path(
    *,
    context: Mapping[str, object],
    filter_name: str,
    cache_key: str,
) -> Path | None:
    """Resolve cache file path for feature-filter indices from context."""
    cache_dir = context.get('feature_filter_cache_dir')
    if cache_dir is None:
        return None
    return Path(str(cache_dir)) / f'{filter_name}_{cache_key}.npz'


def _load_feature_ids_from_cache(cache_path: Path, n_features: int) -> List[int]:
    """Load and validate cached feature indices."""
    with np.load(cache_path, allow_pickle=False) as data:
        keep_feature_ids = np.asarray(data['keep_feature_ids'])
    return [int(fid) for fid in keep_feature_ids.tolist()]


def _save_feature_ids_to_cache(cache_path: Path, keep_feature_ids: Sequence[int]) -> None:
    """Persist feature indices to cache as compressed NPZ."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, keep_feature_ids=np.asarray(keep_feature_ids, dtype=np.int64))


def my_kruskal(
    col_data: np.ndarray,
    col_indices: np.ndarray,
    n_samples: int,
    group_indices: list[np.ndarray],  # список массивов индексов для каждой группы
) -> float:
    """
    Kruskal-Wallis H-test для одной колонки CSC-матрицы.

    Параметры
    ----------
    col_data     : ненулевые значения колонки (csc.data[csc.indptr[j]:csc.indptr[j+1]])
    col_indices  : строковые индексы ненулевых элементов (csc.indices[...])
    n_samples    : полное число строк (n)
    group_indices: group_indices[g] — массив строковых индексов группы g

    Возвращает
    ----------
    p-value (float), или np.nan если тест неприменим
    """
    n = n_samples
    n_zeros = n - len(col_data)

    # --- 1. Ранги ненулевых элементов среди ВСЕХ n значений ----------------
    # Нули занимают позиции 1..n_zeros в общем порядке.
    # Ненулевые элементы начинаются с позиции n_zeros + 1.

    # Сортируем ненулевые значения, получаем ранги внутри них
    nonzero_vals = col_data.astype(np.float64)
    order = np.argsort(nonzero_vals, kind='stable')
    # Обрабатываем ties: каждому уникальному значению — средний ранг
    ranks_local = np.empty(len(nonzero_vals), dtype=np.float64)
    # временно назначаем 1-based ранги среди ненулевых
    ranks_local[order] = np.arange(1, len(nonzero_vals) + 1, dtype=np.float64)
    # Разрешаем ties усреднением
    sorted_vals = nonzero_vals[order]
    unique_vals, inverse, counts = np.unique(sorted_vals, return_inverse=True, return_counts=True)
    # средний ранг для каждого уникального значения (1-based среди ненулевых)
    cum = np.concatenate([[0], np.cumsum(counts)])
    mean_local_ranks = (cum[:-1] + cum[1:] + 1) / 2.0  # (first + last + 1) / 2
    ranks_local = mean_local_ranks[inverse]

    # Сдвигаем ранги ненулевых элементов на n_zeros (они все правее нулей)
    # Но нужно учесть ties между нулями и ненулевыми.
    global_ranks_nonzero = ranks_local + n_zeros  # сдвиг на количество нулей

    # Средний ранг нулей: нули занимают ранги 1..n_zeros
    zero_mean_rank = (n_zeros + 1) / 2.0 if n_zeros > 0 else 0.0

    # --- 2. Для каждой группы считаем сумму рангов -------------------------
    n_groups = len(group_indices)
    if n_groups < 2:
        return np.nan

    # Маска ненулевых: строим dict index->global_rank для быстрого lookup
    rank_map = dict(zip(col_indices, global_ranks_nonzero))

    H_num = 0.0
    n_total_valid = 0

    group_sizes = []
    group_rank_sums = []

    for g_idx in group_indices:
        ng = len(g_idx)
        if ng == 0:
            continue

        # Ранги элементов группы
        r_sum = 0.0
        for i in g_idx:
            r_sum += rank_map.get(int(i), zero_mean_rank)

        group_sizes.append(ng)
        group_rank_sums.append(r_sum)
        n_total_valid += ng

    if len(group_sizes) < 2:
        return np.nan

    n_t = n_total_valid  # должно равняться n

    # --- 3. H-статистика (стандартная формула) ------------------------------
    # H = 12 / (n*(n+1)) * sum(R_i^2 / n_i) - 3*(n+1)
    H = 0.0
    for ng, rs in zip(group_sizes, group_rank_sums):
        H += (rs ** 2) / ng

    H = (12.0 / (n_t * (n_t + 1))) * H - 3.0 * (n_t + 1)

    # --- 4. Поправка на ties ------------------------------------------------
    # T = sum(t^3 - t) для каждой группы ties, C = 1 - T / (n^3 - n)
    # Ties среди ненулевых:
    tie_correction = 1.0
    if len(unique_vals) < len(nonzero_vals):
        T = np.sum(counts ** 3 - counts, dtype=np.float64)
        # Добавляем ties нулей:
        if n_zeros > 1:
            T += n_zeros ** 3 - n_zeros
        denom = float(n_t) ** 3 - n_t
        if denom > 0:
            tie_correction = 1.0 - T / denom

    if tie_correction > 0:
        H /= tie_correction

    if H < 0:
        H = 0.0

    # --- 5. p-value из chi2 с df = n_groups - 1 ----------------------------
    df = len(group_sizes) - 1
    p_value = float(stats.chi2.sf(H, df))
    return p_value


class BaseFeatureFilter(ABC):
    """Common interface for pre-selection feature filters."""

    name: str
    description: str

    @abstractmethod
    def apply_filter(
        self,
        context: Dict[str, object],
    ) -> Dict[str, object]:
        """Return filtered context with feature tables/matrix subsetted by feature ids."""

    def filter_dataset(
        self,
        context: Dict[str, object],
    ) -> Dict[str, object]:
        before_count = int(context['codes_csr'].shape[1])
        if before_count <= 0:
            raise ValueError('Feature filter received empty feature space')

        base_feature_ids = context.get('feature_ids')
        if base_feature_ids is None:
            base_feature_ids_arr = np.arange(before_count, dtype=np.int64)
        else:
            base_feature_ids_arr = np.asarray(base_feature_ids, dtype=np.int64)
            if base_feature_ids_arr.shape[0] != before_count:
                raise ValueError(
                    f'Feature provenance length mismatch for filter {self.name!r}: '
                    f'expected {before_count}, got {base_feature_ids_arr.shape[0]}'
                )

        filtered_context = self.apply_filter(context)
        after_count = int(filtered_context['codes_csr'].shape[1])
        if after_count > before_count:
            raise ValueError(
                f'Filter {self.name!r} increased feature count from {before_count} to {after_count}')
        if after_count <= 0:
            raise ValueError(f'Filter {self.name!r} removed all candidate features')

        keep_feature_ids = filtered_context.get('filtered_feature_ids')
        if keep_feature_ids is None:
            raise ValueError(
                f'Filter {self.name!r} must return filtered_feature_ids to preserve feature provenance'
            )

        keep_feature_ids_arr = np.asarray(keep_feature_ids, dtype=np.int64)
        filtered_context['filtered_feature_ids'] = keep_feature_ids_arr.tolist()
        filtered_context['feature_ids'] = base_feature_ids_arr[keep_feature_ids_arr].astype(np.int64).tolist()
        return filtered_context


class KruskalWallisFeatureFilter(BaseFeatureFilter):
    """Filter features by Kruskal-Wallis significance across distortion groups."""

    name = 'kruskal_wallis'
    description = 'Keep features with p-value <= alpha in Kruskal-Wallis test across groups'

    def __init__(
        self,
        alpha: float = 0.05,
        group_col: str = 'dist_type',
        min_group_size: int = 3,
        batch_size: int = 1,
        show_progress: bool = True,
    ):
        self.alpha = float(alpha)
        self.group_col = group_col
        self.min_group_size = int(min_group_size)
        self.batch_size = batch_size
        self.show_progress = bool(show_progress)

    def apply_filter(
        self,
        context: Dict[str, object],
    ) -> Dict[str, object]:
        codes_csr = context['codes_csr']
        meta_df = context['meta_df']

        alpha = float(context.get('kruskal_alpha', self.alpha))
        min_group_size = int(context.get('kruskal_min_group_size', self.min_group_size))
        group_col = str(context.get('kruskal_group_col', self.group_col))
        show_progress = bool(context.get('kruskal_show_progress', self.show_progress))

        group_values = meta_df[group_col].to_numpy()
        unique_groups = pd.unique(group_values)
        n_samples = int(codes_csr.shape[0])
        n_features = int(codes_csr.shape[1])

        cache_params = {
            'alpha': alpha,
            'group_col': group_col,
            'min_group_size': min_group_size,
        }
        cache_key = _build_filter_cache_key(
            filter_name=self.name,
            params=cache_params,
            meta_df=meta_df,
            codes_shape=(n_samples, n_features),
            group_col=group_col,
        )
        cache_path = _resolve_filter_cache_path(
            context=context,
            filter_name=self.name,
            cache_key=cache_key,
        )
        if cache_path is not None and cache_path.exists():
            try:
                keep_feature_ids = _load_feature_ids_from_cache(cache_path, n_features=n_features)
                # print(f'[cache][feature_filter] hit: {cache_path}')
                filtered_context = dict(context)
                filtered_context['codes_csr'] = codes_csr[:, keep_feature_ids]
                filtered_context['filtered_feature_ids'] = keep_feature_ids
                filtered_context['feature_filter_cache_path'] = str(cache_path)
                return filtered_context
            except Exception as exc:
                print(f'[cache][feature_filter] invalid cache {cache_path}: {exc}. Recomputing...')

        # Предвычисляем индексы строк для каждой группы — один раз
        group_indices = []
        for group in unique_groups:
            idx = np.where(group_values == group)[0]
            if idx.size >= min_group_size:
                group_indices.append(idx)

        codes_csc = codes_csr.tocsc()

        valid_feature_ids = []
        p_values = []

        for fid in tqdm(range(n_features), disable=not show_progress):
            start, stop = codes_csc.indptr[fid], codes_csc.indptr[fid + 1]
            col_data = codes_csc.data[start:stop]
            col_indices = codes_csc.indices[start:stop]

            # Пропускаем константные колонки
            n_nonzero = stop - start
            all_same = (
                n_nonzero == 0
                or (n_nonzero == n_samples and np.all(col_data == col_data[0]))
                or (n_nonzero < n_samples and n_nonzero == 0)
            )
            if all_same and n_nonzero == 0:
                continue  # все нули — константа
            if n_nonzero > 0 and n_nonzero == n_samples and np.all(col_data == col_data[0]):
                continue  # все одинаковые ненулевые

            p_value = my_kruskal(col_data, col_indices, n_samples, group_indices)

            if np.isfinite(p_value):
                valid_feature_ids.append(fid)
                p_values.append(p_value)

        if len(p_values) == 0:
            keep_feature_ids = []
        else:
            rejected, _, _, _ = multipletests(p_values, alpha=alpha, method='fdr_bh')
            keep_feature_ids = [
                fid
                for fid, r in zip(valid_feature_ids, rejected)
                if r
            ]

        if cache_path is not None:
            try:
                _save_feature_ids_to_cache(cache_path, keep_feature_ids)
                # print(f'[cache][feature_filter] saved: {cache_path}')
            except Exception as exc:
                print(f'[cache][feature_filter] failed to save {cache_path}: {exc}')

        filtered_context = dict(context)
        filtered_context['codes_csr'] = codes_csr[:, keep_feature_ids]
        filtered_context['filtered_feature_ids'] = keep_feature_ids
        if cache_path is not None:
            filtered_context['feature_filter_cache_path'] = str(cache_path)
        return filtered_context


class NonZeroMaxFeatureFilter(BaseFeatureFilter):
    """Keep features whose column-wise maximum activation is not zero."""

    name = 'nonzero_max'
    description = 'Keep features with max activation != 0'


    def __init__(
        self,
        show_progress: bool = False,
    ):
        pass

    def apply_filter(
        self,
        context: Dict[str, object],
    ) -> Dict[str, object]:
        codes_csr = context['codes_csr']
        keep_feature_ids = np.flatnonzero(np.asarray(codes_csr.getnnz(axis=0)).ravel() > 0).tolist()

        filtered_context = dict(context)
        filtered_context['codes_csr'] = codes_csr[:, keep_feature_ids]
        filtered_context['filtered_feature_ids'] = keep_feature_ids
        return filtered_context


FILTER_REGISTRY: Mapping[str, BaseFeatureFilter] = {}

FILTER_BUILDERS: Mapping[str, Callable[..., BaseFeatureFilter]] = {
    'nonzero_max': NonZeroMaxFeatureFilter,
    'kruskal_wallis': KruskalWallisFeatureFilter,
}


def get_filter_registry() -> Dict[str, BaseFeatureFilter]:
    """Return a mutable copy of built-in filter registry."""
    return dict(FILTER_REGISTRY)


def load_filter(filter_name: str) -> BaseFeatureFilter:
    """Load built-in feature filter by name."""
    filter_obj = FILTER_REGISTRY.get(filter_name)
    if filter_obj is None:
        available = ', '.join(sorted(FILTER_REGISTRY.keys()))
        raise ValueError(f'Unknown filter {filter_name!r}. Available: {available}')
    return filter_obj


def load_filters(filter_names: Sequence[str]) -> List[BaseFeatureFilter]:
    """Load an ordered sequence of filters."""
    return [load_filter(name) for name in filter_names]


def build_filter(
    filter_name: str,
    params: Mapping[str, object] | None = None,
) -> BaseFeatureFilter:
    """Build a feature filter instance from name and kwargs-like params."""
    builder = FILTER_BUILDERS.get(filter_name)
    kwargs = dict(params or {})
    return builder(**kwargs)
