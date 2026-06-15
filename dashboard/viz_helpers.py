from __future__ import annotations

from functools import lru_cache
from urllib.parse import parse_qs

import numpy as np
from dash import dcc, html

from dashboard.model_catalog import (
    MODEL_FAMILIES,
    discover_dashboard_datasets,
    get_model_record,
    load_selector_cache_feature_table,
    summarize_selector_cache,
)
from dashboard.umap_service import (
    CORR_GARBAGE_THRESHOLD,
    FEATURE_UMAP_CORR_LABEL_FILTERED,
    FEATURE_UMAP_CORR_LABEL_GARBAGE,
    THUMB_SIZE,
    UMAP_DATASET,
    feature_in_activation_cache,
    load_umap_context,
    make_hover_thumb_b64,
)
FILTERED_FEATURE_MESSAGE = "No data. This feature was removed by filtering."

UMAP_HOVER_TOOLTIP_STYLE = {
    "maxWidth": "280px",
    "width": "max-content",
    "boxSizing": "border-box",
    "whiteSpace": "normal",
    "overflowWrap": "anywhere",
    "wordBreak": "break-word",
    "padding": "10px",
    "backgroundColor": "#F8FAFC",
    "border": "1px solid #CBD5E1",
    "borderRadius": "8px",
}

UMAP_TOOLTIP_CLASSNAME = "umap-dash-tooltip"
UMAP_TOOLTIP_ZINDEX = 40


def umap_tooltip_clientside(graph_id: str) -> str:
    """Flip tooltip to the left when the hovered point is near the right edge."""
    return f"""
    function(hoverData) {{
        if (!hoverData || !hoverData.points || !hoverData.points.length) {{
            return [false, window.dash_clientside.no_update, window.dash_clientside.no_update];
        }}
        const pt = hoverData.points[0];
        const bbox = pt.bbox || null;
        if (!bbox) {{
            return [false, window.dash_clientside.no_update, window.dash_clientside.no_update];
        }}
        const graphEl = document.getElementById({graph_id!r});
        const shellWidth = graphEl ? graphEl.clientWidth : 640;
        const centerX = (bbox.x0 + bbox.x1) / 2;
        const direction = centerX > shellWidth * 0.55 ? "left" : "right";
        return [true, bbox, direction];
    }}
    """


def _tooltip_line(text: str, *, margin_top: str = "0") -> html.Div:
    return html.Div(text, style={"fontSize": "12px", "marginTop": margin_top})


def parse_search(search: str | None) -> dict[str, str]:
    if not search:
        return {}
    parsed = parse_qs(search.lstrip("?"))
    return {key: values[0] for key, values in parsed.items() if values}


def visualization_params(search: str | None) -> tuple[str, str, str] | None:
    if search is None:
        return None
    params = parse_search(search)
    if not params and search in ("", "?"):
        return None
    metric = params.get("metric", MODEL_FAMILIES[0])
    dataset = params.get("dataset", discover_dashboard_datasets()[0])
    model_key = params.get("model", "")
    return metric, dataset, model_key


def feature_rows_for_selector(
    metric: str,
    dataset: str,
    model_key: str,
    selector_name: str | None,
) -> list[dict[str, object]]:
    if not selector_name:
        return []

    record = get_model_record(metric, model_key)
    if record is None:
        return []

    summaries = summarize_selector_cache(record.checkpoint_path, dataset)
    summary_by_name = {summary.selector_name: summary for summary in summaries}
    selected_summary = summary_by_name.get(selector_name, summaries[0] if summaries else None)
    if selected_summary is None:
        return []

    feature_table = load_selector_cache_feature_table(str(selected_summary.cache_path))
    if feature_table.empty:
        return []

    return feature_table.to_dict(orient="records")


def feature_comparison_rows(
    metric: str,
    dataset: str,
    model_key: str,
    feature_id: int,
    active_selector_name: str | None,
):
    return _feature_comparison_rows_cached(metric, dataset, model_key, int(feature_id), active_selector_name)


@lru_cache(maxsize=512)
def _feature_comparison_rows_cached(
    metric: str,
    dataset: str,
    model_key: str,
    feature_id: int,
    active_selector_name: str | None,
) -> list[dict[str, object]]:
    record = get_model_record(metric, model_key)
    if record is None:
        return []

    summaries = summarize_selector_cache(record.checkpoint_path, dataset)
    comparison_rows: list[dict[str, object]] = []
    for summary in summaries:
        feature_table = load_selector_cache_feature_table(str(summary.cache_path))
        if feature_table.empty:
            feature_score = None
            feature_rank = None
        else:
            match = feature_table.loc[feature_table["feature_id"] == feature_id]
            if match.empty:
                feature_score = None
                feature_rank = None
            else:
                row = match.iloc[0]
                feature_score = float(row["feature_score"])
                feature_rank = int(row["feature_rank"])

        comparison_rows.append(
            {
                "selector_name": summary.selector_name,
                "feature_score": feature_score,
                "feature_rank": feature_rank,
                "is_active": summary.selector_name == active_selector_name,
            }
        )

    comparison_rows.sort(key=lambda row: (not bool(row["is_active"]), str(row["selector_name"])))
    return comparison_rows


def feature_ids(feature_rows: list[dict[str, object]]) -> list[int]:
    ids: list[int] = []
    for row in feature_rows:
        try:
            ids.append(int(row.get("feature_id", 0)))
        except (TypeError, ValueError):
            continue
    return ids


def image_ranking_dropdown(value: str | None) -> dcc.Dropdown:
    selected_value = value if value in ("iou", "activation") else "iou"
    return dcc.Dropdown(
        id="feature-image-ranking",
        options=[
            {"label": "IoU (default)", "value": "iou"},
            {"label": "Max activation", "value": "activation"},
        ],
        value=selected_value,
        clearable=False,
        className="dash-dropdown feature-image-ranking-dropdown",
    )


SELECTOR_LABELS: dict[str, str] = {
    "topk_abs_corr": "Top |correlation| · distortion type",
    "topk_abs_corr_group": "Top |correlation| · distortion group",
    "topk_mi": "Top mutual information · distortion type",
    "topk_mi_group": "Top mutual information · distortion group",
    "topk_auc_type_patch": "Top ROC-AUC · distortion type · patch",
    "topk_auc_type_image": "Top ROC-AUC · distortion type · image",
    "topk_auc_group_patch": "Top ROC-AUC · distortion group · patch",
    "topk_auc_group_image": "Top ROC-AUC · distortion group · image",
    "topk_iou_type": "Top IoU · distortion type",
    "topk_iou_group": "Top IoU · distortion group",
    "paired_delta_abs_type": "Paired |delta| · distortion type",
    "paired_delta_abs_group": "Paired |delta| · distortion group",
    "paired_delta_signed_type": "Paired signed delta · distortion type",
    "paired_delta_signed_group": "Paired signed delta · distortion group",
    "paired_delta_relative_type": "Paired relative delta · distortion type",
    "paired_delta_relative_group": "Paired relative delta · distortion group",
}


def selector_option_label(selector_name: str) -> str:
    key = str(selector_name).strip()
    if key not in SELECTOR_LABELS:
        raise KeyError(f"Unknown selector label for {key!r}")
    return SELECTOR_LABELS[key]


def select_feature_id(
    feature_rows: list[dict[str, object]],
    current_feature_id: int | None,
    trigger_id: str | None,
    requested_feature_id: int | float | str | None,
) -> tuple[int | None, str]:
    ids = feature_ids(feature_rows)
    if not ids:
        return None, "No selector cache files were found for this model."

    if current_feature_id is not None:
        try:
            current_feature_id = int(current_feature_id)
        except (TypeError, ValueError):
            current_feature_id = None

    if trigger_id == "feature-sort-selector" or current_feature_id not in ids:
        selected_feature_id = ids[0]
    elif trigger_id == "feature-prev":
        current_index = ids.index(current_feature_id)
        selected_feature_id = ids[max(0, current_index - 1)]
    elif trigger_id == "feature-next":
        current_index = ids.index(current_feature_id)
        selected_feature_id = ids[min(len(ids) - 1, current_index + 1)]
    elif trigger_id == "feature-jump-input":
        if requested_feature_id in (None, ""):
            selected_feature_id = current_feature_id if current_feature_id in ids else ids[0]
        else:
            try:
                requested_id = int(requested_feature_id)
            except (TypeError, ValueError):
                return current_feature_id, "Enter a valid feature id."
            selected_feature_id = requested_id
            if requested_id not in ids:
                return selected_feature_id, f"Feature {requested_id} is not in the current selector."
    elif trigger_id == "umap-graph":
        if requested_feature_id in (None, ""):
            selected_feature_id = current_feature_id if current_feature_id in ids else ids[0]
        else:
            try:
                requested_id = int(requested_feature_id)
            except (TypeError, ValueError):
                return current_feature_id, "Invalid feature id from UMAP click."
            selected_feature_id = requested_id
            if requested_id not in ids:
                return selected_feature_id, f"Feature {requested_id} is not in the current selector."
    else:
        selected_feature_id = current_feature_id if current_feature_id in ids else ids[0]

    return selected_feature_id, f"Feature {selected_feature_id} of {len(ids)}"


def feature_unavailable_message(
    metric: str,
    model_key: str,
    feature_id: int,
    *,
    activation_dataset: str,
) -> str | None:
    if feature_in_activation_cache(metric, activation_dataset, model_key, int(feature_id)):
        return None
    return FILTERED_FEATURE_MESSAGE


def build_feature_umap_hover_tooltip(
    feature_id: int,
    mean_val: float,
    std_val: float,
    nonzero: float,
    corr_label: str,
    *,
    corr_source_label: str = "corr(group_patch)",
) -> html.Div:
    """Dash tooltip body for a feature point on the Features UMAP."""
    label = str(corr_label or "")
    children: list[object]

    if label == FEATURE_UMAP_CORR_LABEL_FILTERED:
        children = [
            _tooltip_line(f"feature_id={feature_id}"),
            _tooltip_line(FILTERED_FEATURE_MESSAGE, margin_top="4px"),
        ]
    elif label == FEATURE_UMAP_CORR_LABEL_GARBAGE:
        children = [
            _tooltip_line(f"feature_id={feature_id}"),
            _tooltip_line(
                f"No strong distortion correlation (max |r| < {CORR_GARBAGE_THRESHOLD:.2f}).",
                margin_top="4px",
            ),
        ]
        if nonzero > 0 or mean_val > 0:
            children.extend([
                _tooltip_line(f"mean={mean_val:.6f}", margin_top="4px"),
                _tooltip_line(f"std={std_val:.6f}", margin_top="2px"),
                _tooltip_line(f"nonzero_frac={nonzero:.3f}", margin_top="2px"),
            ])
    else:
        children = [
            _tooltip_line(f"feature_id={feature_id}"),
            _tooltip_line(f"mean={mean_val:.6f}", margin_top="4px"),
            _tooltip_line(f"std={std_val:.6f}", margin_top="2px"),
            _tooltip_line(f"nonzero_frac={nonzero:.3f}", margin_top="2px"),
        ]
        if label:
            children.append(_tooltip_line(f"{corr_source_label}={label}", margin_top="4px"))

    return html.Div(children, style=UMAP_HOVER_TOOLTIP_STYLE)


def feature_empty_state(message: str) -> html.Div:
    return html.Div(message, className="feature-empty")


def build_feature_detail_content(
    metric: str,
    dataset: str,
    model_key: str,
    feature_id: int | None,
    selector_name: str | None = None,
) -> list[object] | html.Div:
    record = get_model_record(metric, model_key)
    if record is None:
        return html.Div("No selector cache files were found for this model.", className="feature-empty")

    if not selector_name:
        summaries = summarize_selector_cache(record.checkpoint_path, dataset)
        if not summaries:
            return html.Div("No selector cache files were found for this model.", className="feature-empty")
        selector_name = summaries[0].selector_name

    rows = feature_rows_for_selector(metric, dataset, model_key, selector_name)
    if not rows:
        return html.Div("No selector cache files were found for this model.", className="feature-empty")

    selected_ids = feature_ids(rows)
    if not selected_ids:
        return html.Div("No selector cache files were found for this model.", className="feature-empty")

    try:
        selected_feature_id = int(feature_id)
    except (TypeError, ValueError):
        selected_feature_id = selected_ids[0]

    unavailable = feature_unavailable_message(
        metric,
        model_key,
        selected_feature_id,
        activation_dataset=UMAP_DATASET,
    )
    if unavailable is not None:
        return feature_empty_state(unavailable)

    comparison_rows = feature_comparison_rows(
        metric,
        dataset,
        model_key,
        selected_feature_id,
        selector_name,
    )
    return feature_detail_children(
        selector_name or "selector",
        rows,
        selected_feature_id,
        comparison_rows,
    )


def feature_detail_children(
    selector_name: str,
    feature_rows: list[dict[str, object]],
    selected_feature_id: int | None,
    comparison_rows: list[dict[str, object]],
) -> list[object]:
    ids = feature_ids(feature_rows)
    if not ids:
        return [html.Div("No selector cache files were found for this model.", className="feature-empty")]

    comparison_children: list[object]
    if comparison_rows:
        comparison_children = [
            html.Div("Values from all selectors", className="feature-comparison-title"),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span(
                                        selector_option_label(str(row["selector_name"])),
                                        className="comparison-selector-name",
                                    ),
                                ],
                                className="comparison-card-header",
                            ),
                            html.Div(
                                "n/a" if row["feature_score"] is None else f"{float(row['feature_score']):.6f}",
                                className="comparison-score",
                            ),
                            html.Div(
                                "rank n/a" if row["feature_rank"] is None else f"rank {int(row['feature_rank'])}",
                                className="comparison-rank",
                            ),
                        ],
                        className="comparison-card" + (" comparison-card-active" if row["is_active"] else ""),
                    )
                    for row in comparison_rows
                ],
                className="feature-comparison-grid",
            ),
        ]
    else:
        comparison_children = [
            html.Div("No selector comparison data available for this feature.", className="feature-empty")
        ]

    if selected_feature_id not in ids:
        return [
            html.Div(
                [
                    html.Div("Feature detail", className="feature-detail-kicker"),
                    html.Div(str(selected_feature_id), className="feature-detail-number"),
                    html.Div(
                        "Not ranked in the active selector.",
                        className="feature-detail-subtitle",
                    ),
                ],
                className="feature-detail-hero",
            ),
            html.Div(comparison_children, className="feature-comparison-block"),
        ]

    selected_id = int(selected_feature_id)
    selected_row = feature_rows[ids.index(selected_id)]
    feature_rank = int(selected_row.get("feature_rank", ids.index(selected_id) + 1))

    return [
        html.Div(
            [
                html.Div("Feature detail", className="feature-detail-kicker"),
                html.Div(str(selected_id), className="feature-detail-number"),
                html.Div(f"Rank {feature_rank} of {len(ids)}", className="feature-detail-subtitle"),
            ],
            className="feature-detail-hero",
        ),
        html.Div(comparison_children, className="feature-comparison-block"),
    ]


@lru_cache(maxsize=4096)
def cached_hover_thumb(metric: str, model_key: str, img_idx: int) -> str | None:
    context = load_umap_context(metric, UMAP_DATASET, model_key)
    return make_hover_thumb_b64(context, img_idx)


@lru_cache(maxsize=64)
def cached_hover_meta_line(metric: str, model_key: str, img_idx: int) -> str | None:
    context = load_umap_context(metric, UMAP_DATASET, model_key)
    if img_idx < 0 or img_idx >= context.n_images_used:
        return None
    return (
        f"image_idx={img_idx} | type={context.dist_type_arr[img_idx]} | "
        f"group={context.dist_group_arr[img_idx]} | "
        f"level={int(context.dist_level_arr[img_idx])} | "
        f"mos={float(context.mos_arr[img_idx]):.3f}"
    )


def hover_image_idx(hover_data: dict | None) -> int | None:
    if not hover_data:
        return None
    pt = hover_data["points"][0]
    customdata = pt.get("customdata", None)
    if isinstance(customdata, (list, tuple, np.ndarray)) and len(customdata) >= 1:
        try:
            return int(customdata[0])
        except (TypeError, ValueError):
            pass
    try:
        return int(pt.get("pointNumber", -1))
    except (TypeError, ValueError):
        return None
