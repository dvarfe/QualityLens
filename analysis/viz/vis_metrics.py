"""Generalized visualization for relationship metrics (correlation, MI, etc.)."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from analysis.viz.vis_correlations import plot_metric_heatmap


def plot_similarity_heatmap(
    metric_df: pd.DataFrame,
    metric_type: str = 'custom',
    top_k: int = 30,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = 'Feature-Relationship Heatmap',
    metric_label: Optional[str] = None,
    use_abs_ranking: Optional[bool] = None,
    center: Optional[float] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Optional[str]:
    """
    Generic heatmap visualization for feature-relationship metrics.

    Adapts visualization parameters (colormap, center, vmin/vmax, ranking)
    based on metric type, with ability to override for custom types.

    Parameters
    ----------
    metric_df : pd.DataFrame
        DataFrame with shape (n_categories, n_features), values are metric scores.
    metric_type : {'correlation', 'mutual_information', 'custom'}, default 'custom'
        Type of metric, determines automatic parameter selection:
        - 'correlation': uses RdBu_r colormap, center=0.0, vmin=-1, vmax=1, abs ranking
        - 'mutual_information': uses viridis colormap, center=None, vmin=0, vmax=max, regular ranking
        - 'custom': uses explicit parameters (use_abs_ranking, center, vmin, vmax, cmap)
    top_k : int, default 30
        Number of top features to display (selected by importance rank).
    figsize : tuple, optional
        Figure size (width, height). If None, computed automatically.
    title : str, default 'Feature-Relationship Heatmap'
        Plot title.
    metric_label : str, optional
        Colorbar label. If None, defaults based on metric_type.
    use_abs_ranking : bool, optional
        If True, ranks features by absolute max value. If None, defaults based on metric_type.
    center : float, optional
        Value to center colormap symmetrically (for diverging maps like RdBu_r).
        If None, colormap is not centered.
    vmin : float, optional
        Minimum value for colormap scale. If None, defaults based on metric_type.
    vmax : float, optional
        Maximum value for colormap scale. If None, defaults based on metric_type.
    cmap : str, optional
        Matplotlib colormap name. If None, defaults based on metric_type.
    save_path : str, optional
        If provided, save figure to this path.
    show : bool, default True
        If True, display the figure in the notebook/interface.

    Returns
    -------
    str or None
        Path to saved figure if save_path was provided, otherwise None.

    Examples
    --------
    >>> # Correlation heatmap (auto-configured)
    >>> plot_similarity_heatmap(corr_df, metric_type='correlation', top_k=30, title='Correlations')
    >>>
    >>> # Mutual Information heatmap (auto-configured)
    >>> plot_similarity_heatmap(mi_df, metric_type='mutual_information', top_k=30, title='MI')
    >>>
    >>> # Custom metric with explicit colormap parameters
    >>> plot_similarity_heatmap(
    ...     custom_metric_df,
    ...     metric_type='custom',
    ...     cmap='coolwarm',
    ...     center=0.5,
    ...     vmin=0,
    ...     vmax=1,
    ...     use_abs_ranking=False
    ... )
    """

    # Auto-configure parameters based on metric_type
    if metric_type == 'correlation':
        if metric_label is None:
            metric_label = 'Pearson r'
        if use_abs_ranking is None:
            use_abs_ranking = True
        if center is None:
            center = 0.0
        if vmin is None:
            vmin = -1.0
        if vmax is None:
            vmax = 1.0
        if cmap is None:
            cmap = 'RdBu_r'

    elif metric_type == 'mutual_information':
        if metric_label is None:
            metric_label = 'Mutual Information (nats)'
        if use_abs_ranking is None:
            use_abs_ranking = False
        if center is None:
            center = None
        if vmin is None:
            vmin = 0.0
        if vmax is None:
            vmax = metric_df.max().max()
        if cmap is None:
            cmap = 'viridis'

    elif metric_type == 'custom':
        # For custom type, use explicit parameters or raise if required ones missing
        if metric_label is None:
            metric_label = 'Metric value'
        if use_abs_ranking is None:
            use_abs_ranking = True
        if cmap is None:
            cmap = 'viridis'
        # center, vmin, vmax can remain None for auto-scaling

    else:
        available = "'correlation', 'mutual_information', 'custom'"
        raise ValueError(f"Unknown metric_type: {metric_type!r}. Available: {available}")

    return plot_metric_heatmap(
        metric_df=metric_df,
        top_k=top_k,
        figsize=figsize,
        title=title,
        metric_label=metric_label,
        use_abs_ranking=use_abs_ranking,
        center=center,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        save_path=save_path,
        show=show,
    )


def infer_metric_type_from_table_key(table_key: str) -> str:
    """Map selector ``metric_tables`` keys (e.g. ``corr_type_df``) to plot metric_type."""
    key = str(table_key).lower()
    if key.startswith('corr_'):
        return 'correlation'
    if key.startswith('mi_'):
        return 'mutual_information'
    return 'custom'


def plot_selector_metric_tables(
    selector_result,
    *,
    top_k: int = 30,
    show: bool = True,
) -> None:
    """Plot all metric tables produced by a feature selector run."""
    for table_key, metric_df in selector_result.metric_tables.items():
        if not isinstance(metric_df, pd.DataFrame) or metric_df.empty:
            continue
        title = f'{selector_result.selector_name}: {table_key}'
        plot_similarity_heatmap(
            metric_df,
            metric_type=infer_metric_type_from_table_key(table_key),
            top_k=top_k,
            title=title,
            show=show,
        )
