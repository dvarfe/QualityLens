from __future__ import annotations

from pathlib import Path

import dash
import numpy as np
from dash import Input, Output, State, ALL, callback, clientside_callback, ctx, dcc, html, no_update

from dashboard.layout import page_back_nav
from dashboard.umap_service import (
    DEFAULT_AGGREGATION_MODE,
    FEATURE_UMAP_FILTERED_HELP,
    FEATURE_UMAP_GARBAGE_HELP,
    UMAP_DATASET,
    build_features_umap,
    empty_umap_figure,
    format_feature_umap_status,
)
from analysis.viz.vis_heatmaps_plotly import (
    TOGGLE_HEATMAP_OVERLAY_CLIENTSIDE,
    empty_heatmap_figure,
    heatmap_overlay_checklist_props,
    set_heatmap_overlay_visible,
)
from dashboard.image_utils import overlay_show_heatmap_enabled
from dashboard.user_image_service import (
    FeatureMapRequest,
    list_baseline_examples,
    list_baseline_example_records,
    render_feature_overlay,
)
from analysis.viz.umap_plot import apply_feature_umap_highlight
from dashboard.viz_helpers import (
    UMAP_TOOLTIP_CLASSNAME,
    UMAP_TOOLTIP_ZINDEX,
    build_feature_detail_content,
    build_feature_umap_hover_tooltip,
    umap_tooltip_clientside,
    visualization_params,
)

HEATMAP_GRAPH_CONFIG = {
    "displayModeBar": False,
    "responsive": False,
    "scrollZoom": False,
    "doubleClick": "reset",
}
UMAP_GRAPH_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
}


ROOT = Path(__file__).resolve().parents[1]

dash.register_page(__name__, path="/feature-maps", name="Feature maps", title="Feature maps")


def _example_label(path: str) -> str:
    try:
        return Path(path).name
    except Exception:
        return str(path)


def _help_desc_line(label: str, description: str) -> html.Div:
    return html.Div(
        [html.Strong(label), html.Span(f" — {description}", className="help-desc")],
        className="help-desc-line",
    )


def _fm_features_umap_help() -> html.Div:
    return html.Div(
        [
            html.Span("?", className="upload-help viz-sae-help-trigger", **{"aria-label": "Features UMAP help"}),
            html.Div(
                [
                    html.Div("Features UMAP", className="viz-help-popover-title"),
                    html.Div(
                        "Each point is one SAE feature (decoder atom) projected to 2D (UMAP). "
                        "Click a point to select that feature id.",
                        className="viz-help-popover-lead",
                    ),
                    html.Div(
                        "Point color shows the distortion group with the strongest patch-level |correlation|.",
                        className="viz-help-popover-lead",
                    ),
                    _help_desc_line("filtered", FEATURE_UMAP_FILTERED_HELP),
                    _help_desc_line("garbage", FEATURE_UMAP_GARBAGE_HELP),
                    html.Div(
                        "filtered and garbage points are hidden by default; click their legend entries to show them.",
                        className="viz-help-popover-lead",
                    ),
                    html.Div(
                        "Hover a point for a quick summary; click to select the feature.",
                        className="viz-help-popover-lead",
                    ),
                ],
                className="viz-sae-help-popover viz-umap-help-popover",
            ),
        ],
        className="viz-sae-help-wrap viz-umap-help-wrap",
    )


layout = html.Div(
    [
        page_back_nav(),
        html.Div(
            [
                html.Div("xIQA model browser", className="app-kicker"),
                html.H1("Feature maps", className="app-title"),
            ],
            className="hero-card",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Div("Input image", className="panel-label"),
                        html.Div(
                            [
                                html.Div("Baseline examples", className="section-label"),
                                html.Div(id="fm-baseline-grid", className="baseline-grid", children=[]),
                                html.Div(
                                    "No baseline images found yet. Add files under assets/examples/<model_key>/",
                                    id="fm-baseline-hint",
                                    className="mock-summary-meta",
                                    style={"marginTop": "8px"},
                                ),
                            ],
                            className="form-block",
                        ),
                        html.Div(
                            [
                                html.Div("Upload your image", className="section-label"),
                                dcc.Upload(
                                    id="fm-upload",
                                    children=html.Div(
                                        [
                                            html.Span(
                                                "?",
                                                className="upload-help",
                                                **{
                                                    "aria-label": "Oversized images are center-cropped to 512 by 512 before processing.",
                                                    "data-tooltip": "Oversized images are center-cropped to 512×512 before processing.",
                                                },
                                            ),
                                            html.Div(["Drag and drop or ", html.A("select an image")]),
                                        ]
                                    ),
                                    accept="image/png,image/jpeg,image/jpg",
                                    multiple=False,
                                    className="upload-card",
                                ),
                                html.Div(
                                    id="fm-upload-filename",
                                    className="mock-summary-meta",
                                    style={"marginTop": "8px"},
                                ),
                            ],
                            className="form-block",
                        ),
                    ],
                    className="mock-card",
                ),
                html.Div(
                    [
                        html.Div("Features UMAP", className="panel-label"),
                        _fm_features_umap_help(),
                        html.Div(
                            [
                                html.Div(id="fm-umap-status", className="umap-status"),
                                dcc.Store(id="fm-umap-cache", data=None),
                                dcc.Loading(
                                    id="fm-umap-graph-loading",
                                    type="circle",
                                    color="#2563eb",
                                    className="loading-block umap-graph-loading",
                                    children=dcc.Graph(
                                        id="fm-umap-graph",
                                        figure=empty_umap_figure("Loading feature UMAP..."),
                                        clear_on_unhover=True,
                                        config=UMAP_GRAPH_CONFIG,
                                        className="umap-graph",
                                        style={"height": "min(48vh, 520px)", "minHeight": "360px"},
                                    ),
                                ),
                                dcc.Tooltip(
                                    id="fm-umap-tooltip",
                                    className=UMAP_TOOLTIP_CLASSNAME,
                                    zindex=UMAP_TOOLTIP_ZINDEX,
                                    direction="right",
                                ),
                            ],
                            className="umap-hover-shell",
                        ),
                    ],
                    className="placeholder-card viz-umap-card",
                ),
                html.Div(
                    [
                        html.Div("Overlay controls", className="panel-label"),
                        html.Div(
                            [
                                html.Div("Feature id", className="section-label"),
                                dcc.Input(
                                    id="fm-feature-id",
                                    type="number",
                                    min=0,
                                    step=1,
                                    value=0,
                                    debounce=True,
                                    className="feature-jump-input",
                                ),
                                html.Div(
                                    dcc.Loading(
                                        id="fm-feature-detail-loading",
                                        type="default",
                                        color="#2563eb",
                                        className="loading-block feature-detail-body-loading",
                                        children=html.Div(
                                            id="fm-feature-detail-body",
                                            className="feature-detail-card",
                                            children=[
                                                html.Div(
                                                    "Enter a feature id to see statistics.",
                                                    className="feature-empty",
                                                ),
                                            ],
                                        ),
                                    ),
                                    style={"marginTop": "16px"},
                                ),
                                html.Div(
                                    id="fm-status",
                                    className="home-status",
                                    style={"marginTop": "12px"},
                                ),
                                dcc.Checklist(
                                    id="fm-show-heatmap-overlay",
                                    style={"marginTop": "12px"},
                                    **heatmap_overlay_checklist_props(),
                                ),
                                dcc.Store(id="fm-overlay-cache", data=None),
                                dcc.Loading(
                                    id="fm-output-loading",
                                    type="circle",
                                    color="#2563eb",
                                    className="loading-block",
                                    children=dcc.Graph(
                                        id="fm-overlay-graph",
                                        figure=empty_heatmap_figure("Select an image and feature id."),
                                        config=HEATMAP_GRAPH_CONFIG,
                                        className="heatmap-graph fm-overlay-graph",
                                    ),
                                ),
                            ],
                            className="mock-placeholder",
                        ),
                    ],
                    className="placeholder-card",
                ),
            ],
            # Stack the input card above the overlay controls
            className="mock-grid mock-grid-vertical",
        ),
        dcc.Store(id="fm-baseline-records", data=None),
        dcc.Store(id="fm-selected-baseline-path", data=None),
    ],
    className="app-shell",
)


@callback(
    Output("fm-baseline-records", "data"),
    Output("fm-baseline-grid", "children"),
    Output("fm-baseline-hint", "style"),
    Input("_pages_location", "search"),
)
def init_baselines(search: str | None):
    params = visualization_params(search)
    if params is None:
        return None, [], {"display": "block"}
    metric, dataset, model_key = params
    if not model_key:
        return None, [], {"display": "block"}

    records = list_baseline_example_records(model_key=model_key)

    thumbs = []
    for rec in records:
        path = str(rec.get("path", ""))
        url = str(rec.get("url", ""))
        label = str(rec.get("label", ""))
        thumbs.append(
            html.Button(
                [
                    html.Img(src=url, alt=label, className="baseline-thumb-img"),
                    html.Div(
                        [
                            html.Div(label, className="baseline-thumb-label"),
                        ],
                        className="baseline-thumb-meta",
                    ),
                ],
                id={"type": "fm-baseline-thumb", "path": path},
                n_clicks=0,
                className="baseline-thumb",
            )
        )

    hint_style = {"display": "none"} if records else {"display": "block"}
    return records, thumbs, hint_style


@callback(
    Output("fm-selected-baseline-path", "data"),
    Output("fm-feature-id", "value"),
    Output("fm-upload", "contents"),
    Output("fm-upload", "filename"),
    Input({"type": "fm-baseline-thumb", "path": ALL}, "n_clicks"),
    State("fm-baseline-records", "data"),
    State("fm-feature-id", "value"),
    prevent_initial_call=True,
)
def select_baseline_from_thumb(_clicks, records, current_feature_id):
    triggered = ctx.triggered_id
    if not isinstance(triggered, dict) or triggered.get("type") != "fm-baseline-thumb":
        return no_update, no_update, no_update, no_update
    selected_path = str(triggered.get("path", ""))
    if not selected_path:
        return no_update, no_update, no_update, no_update

    default_fid = None
    if isinstance(records, list):
        for rec in records:
            if str(rec.get("path", "")) == selected_path:
                default_fid = rec.get("default_feature_id", None)
                break

    if default_fid is None:
        return selected_path, no_update, None, None
    try:
        return selected_path, int(default_fid), None, None
    except Exception:
        return selected_path, no_update, None, None


@callback(
    Output("fm-umap-cache", "data"),
    Input("_pages_location", "search"),
    running=[
        (Output("fm-umap-status", "className"), "umap-status is-loading", "umap-status"),
        (Output("fm-umap-status", "children"), "Loading feature UMAP embeddings…", ""),
    ],
)
def preload_fm_umap(search: str | None):
    params = visualization_params(search)
    if params is None:
        return None

    metric, _selection_dataset, model_key = params
    if not model_key:
        return None

    try:
        features_fig, features_info = build_features_umap(
            metric,
            model_key,
            UMAP_DATASET,
            DEFAULT_AGGREGATION_MODE,
            hide_filtered_garbage=True,
        )
        return {
            "figure": features_fig.to_plotly_json(),
            "status": format_feature_umap_status(features_info, "group"),
        }
    except Exception as exc:
        return {
            "figure": empty_umap_figure(f"Feature UMAP unavailable: {exc}").to_plotly_json(),
            "status": f"Feature UMAP unavailable: {exc}",
        }


def _parse_feature_id(value) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@callback(
    Output("fm-umap-graph", "figure"),
    Output("fm-umap-status", "children", allow_duplicate=True),
    Output("fm-umap-status", "className", allow_duplicate=True),
    Input("fm-umap-cache", "data"),
    Input("fm-feature-id", "value"),
    prevent_initial_call=True,
)
def display_fm_umap(cache, feature_id_value):
    if not cache:
        return (
            empty_umap_figure("Loading feature UMAP...").to_plotly_json(),
            "Loading feature UMAP embeddings…",
            "umap-status is-loading",
        )
    figure = cache.get("figure")
    if not figure:
        message = cache.get("status", "Feature UMAP unavailable.")
        return empty_umap_figure(message).to_plotly_json(), message, "umap-status"
    highlighted = apply_feature_umap_highlight(figure, _parse_feature_id(feature_id_value))
    return highlighted, cache.get("status", ""), "umap-status"


def _feature_id_from_umap_point(point: dict) -> int | None:
    customdata = point.get("customdata")
    if not isinstance(customdata, (list, tuple, np.ndarray)) or len(customdata) < 1:
        return None
    try:
        return int(customdata[0])
    except (TypeError, ValueError):
        return None


clientside_callback(
    umap_tooltip_clientside("fm-umap-graph"),
    Output("fm-umap-tooltip", "show"),
    Output("fm-umap-tooltip", "bbox"),
    Output("fm-umap-tooltip", "direction"),
    Input("fm-umap-graph", "hoverData"),
)


@callback(
    Output("fm-umap-tooltip", "children"),
    Input("fm-umap-graph", "hoverData"),
)
def display_fm_umap_tooltip(hover_data):
    if not hover_data:
        return no_update

    point = hover_data["points"][0]
    customdata = point.get("customdata")
    if not isinstance(customdata, (list, tuple, np.ndarray)) or len(customdata) < 4:
        return no_update

    try:
        feature_id = int(customdata[0])
        mean_val = float(customdata[1])
        std_val = float(customdata[2])
        nonzero = float(customdata[3])
    except (TypeError, ValueError):
        return no_update

    corr_label = str(point.get("fullData", {}).get("name", ""))
    return build_feature_umap_hover_tooltip(
        feature_id,
        mean_val,
        std_val,
        nonzero,
        corr_label,
    )


@callback(
    Output("fm-feature-id", "value", allow_duplicate=True),
    Input("fm-umap-graph", "clickData"),
    prevent_initial_call=True,
)
def select_feature_from_umap(click_data):
    if not click_data:
        return no_update

    feature_id = _feature_id_from_umap_point(click_data["points"][0])
    if feature_id is None:
        return no_update
    return feature_id


@callback(
    Output("fm-upload-filename", "children"),
    Input("fm-upload", "filename"),
)
def show_upload_filename(filename: str | None):
    if not filename:
        return ""
    return f"Selected upload: {filename}"


@callback(
    Output("fm-overlay-cache", "data"),
    Output("fm-status", "children"),
    Input("_pages_location", "search"),
    Input("fm-selected-baseline-path", "data"),
    Input("fm-upload", "contents"),
    Input("fm-upload", "filename"),
    Input("fm-feature-id", "value"),
    State("fm-baseline-records", "data"),
    prevent_initial_call=False,
)
def load_fm_overlay_cache(
    search: str | None,
    baseline_path: str | None,
    upload_contents: str | None,
    upload_filename: str | None,
    feature_id_value,
    baseline_records,
):
    params = visualization_params(search)
    if params is None:
        return None, "Missing page parameters."
    metric, dataset, model_key = params
    if not model_key:
        return None, "Select a model on the Home page first."

    # Decide source image
    image_path = None
    if baseline_path:
        image_path = str(baseline_path)
    elif upload_contents:
        image_path = None  # handled by service using upload_contents
    else:
        # Default to first baseline if available
        if isinstance(baseline_records, list) and baseline_records:
            image_path = str(baseline_records[0].get("path", ""))
            baseline_path = image_path

    try:
        feature_id = int(feature_id_value) if feature_id_value is not None else 0
    except Exception:
        feature_id = 0

    if not upload_contents and not image_path:
        return None, "Choose a baseline image or upload your own."

    request = FeatureMapRequest(
        metric=str(metric),
        dataset=str(dataset),
        model_key=str(model_key),
        feature_id=int(feature_id),
        baseline_image_path=str(image_path) if image_path is not None and not upload_contents else None,
        upload_contents=upload_contents,
        upload_filename=upload_filename,
    )
    try:
        overlay_figure = render_feature_overlay(request)
    except Exception as exc:
        return None, f"Failed to render overlay: {exc}"

    if not overlay_figure:
        return None, "Overlay unavailable."
    return overlay_figure, ""


@callback(
    Output("fm-overlay-graph", "figure"),
    Input("fm-overlay-cache", "data"),
    State("fm-show-heatmap-overlay", "value"),
)
def render_fm_overlay_figure(cache, show_heatmap_value):
    if not isinstance(cache, dict):
        return empty_heatmap_figure("Select an image and feature id.").to_plotly_json()
    return set_heatmap_overlay_visible(cache, overlay_show_heatmap_enabled(show_heatmap_value))


clientside_callback(
    TOGGLE_HEATMAP_OVERLAY_CLIENTSIDE,
    Output("fm-overlay-graph", "figure", allow_duplicate=True),
    Input("fm-show-heatmap-overlay", "value"),
    State("fm-overlay-graph", "figure"),
    prevent_initial_call=True,
)


@callback(
    Output("fm-feature-detail-body", "children"),
    Input("_pages_location", "search"),
    Input("fm-feature-id", "value"),
)
def render_fm_feature_detail(search: str | None, feature_id_value):
    params = visualization_params(search)
    if params is None:
        return html.Div("Missing page parameters.", className="feature-empty")

    metric, dataset, model_key = params
    if not model_key:
        return html.Div("Select a model on the Home page first.", className="feature-empty")

    try:
        feature_id = int(feature_id_value) if feature_id_value is not None else None
    except (TypeError, ValueError):
        return html.Div("Enter a valid feature id.", className="feature-empty")

    if feature_id is None:
        return html.Div("Enter a feature id to see statistics.", className="feature-empty")

    return build_feature_detail_content(metric, dataset, model_key, feature_id)

