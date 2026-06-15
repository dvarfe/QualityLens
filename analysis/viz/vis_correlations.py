"""Visualization helpers for correlation and metric heatmaps."""

from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    top_k: int = 30,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = 'Feature-Distortion Correlation',
    save_path: Optional[str] = None,
    show: bool = True,
) -> Optional[str]:
    """
    Heatmap correlations (n_categories x top_k_features).

    Top-k features are selected by maximum absolute correlation
    with at least one category.
    """
    return plot_metric_heatmap(
        metric_df=corr_df,
        top_k=top_k,
        figsize=figsize,
        title=title,
        metric_label='Pearson r',
        use_abs_ranking=True,
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        save_path=save_path,
        show=show,
    )


def plot_metric_heatmap(
    metric_df: pd.DataFrame,
    top_k: int = 30,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = 'Feature-Distortion Metric',
    metric_label: str = 'Metric value',
    use_abs_ranking: bool = True,
    center: Optional[float] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    cmap: Optional[str] = None,
) -> Optional[str]:
    """Generic heatmap for correlations, MI, and other metrics."""
    if use_abs_ranking:
        rank_series = metric_df.abs().max(axis=0)
    else:
        rank_series = metric_df.max(axis=0)

    top_features = rank_series.nlargest(top_k).index.tolist()
    plot_data = metric_df.loc[:, top_features]

    if figsize is None:
        figsize = (max(12, top_k // 2), max(4, len(metric_df.index)))

    fig, ax = plt.subplots(figsize=figsize)
    annot = len(top_features) <= 20
    kwargs = dict(
        ax=ax,
        cmap= cmap if cmap is not None else 'RdBu_r',
        center=center,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.3,
        annot=annot,
        cbar_kws={'label': metric_label},
    )
    if annot:
        kwargs['fmt'] = '.2f'

    sns.heatmap(plot_data, **kwargs)
    ax.set_xlabel('Feature ID')
    ax.set_ylabel('Distortion category')
    ax.set_title(title)
    plt.tight_layout()

    saved: Optional[str] = None
    if save_path is not None:
        save_path_obj = Path(save_path)
        save_path_obj.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path_obj, dpi=200, bbox_inches='tight')
        saved = str(save_path_obj)

    if show:
        plt.show()

    plt.close(fig)
    return saved
