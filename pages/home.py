from __future__ import annotations

from urllib.parse import urlencode

import dash
from dash import Input, Output, State, callback, dcc, html, no_update

from dashboard.model_catalog import (
    METRIC_DESCRIPTIONS,
    MODEL_FAMILIES,
    build_model_option_label,
    discover_dashboard_dataset_options,
    discover_dashboard_datasets,
    discover_models_for_metric,
)

dash.register_page(__name__, path="/", name="Home", title="xIQA Dash Browser")

# Paste your git README URL (Docker deployment section) here.
DOCKER_DEPLOY_README_URL = ""

initial_metric = MODEL_FAMILIES[0]
initial_records = discover_models_for_metric(initial_metric)
initial_options = [{"label": build_model_option_label(r), "value": r.model_key} for r in initial_records]


def _metric_description_content(metric: str | None):
    if not metric:
        return ""
    key = metric.strip().upper()
    paragraphs = METRIC_DESCRIPTIONS.get(key)
    if not paragraphs:
        return ""
    return html.Div(
        [
            html.Div(key, className="metric-desc-name"),
            *[html.P(text, className="metric-desc-text") for text in paragraphs],
        ],
        className="metric-desc-block",
    )


def _deployment_warning() -> html.Div:
    link = str(DOCKER_DEPLOY_README_URL or "").strip()
    deploy_ref = (
        html.A(
            "Docker deployment",
            href=link,
            target="_blank",
            rel="noopener noreferrer",
            className="home-deploy-warning-link",
        )
        if link
        else html.Span("Docker deployment", className="home-deploy-warning-em")
    )
    return html.Div(
        [
            html.Div("Hosting notice", className="home-deploy-warning-title"),
            html.P(
                [
                    "This Hugging Face Spaces demo can be slow or unstable (cold starts, memory limits, timeouts). ",
                    "For reliable use we recommend ",
                    deploy_ref,
                    " — see the repository README for setup instructions.",
                ],
                className="home-deploy-warning-text",
            ),
        ],
        className="home-deploy-warning",
        role="note",
    )


layout = html.Div(
    [
        _deployment_warning(),
        html.Div(
            [
                html.Div("xIQA model browser", className="app-kicker"),
                html.H1("Choose a trained model and dataset", className="app-title"),
            ],
            className="hero-card",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Div(
                            [
                                html.Label("1. Metric family", className="section-label"),
                                dcc.RadioItems(
                                    id="metric-choice",
                                    options=[{"label": m, "value": m} for m in MODEL_FAMILIES],
                                    value=MODEL_FAMILIES[0],
                                    className="metric-switch",
                                    labelClassName="metric-pill",
                                    inputClassName="metric-input",
                                ),
                                html.Div(
                                    _metric_description_content(initial_metric),
                                    id="metric-description",
                                    className="metric-descriptions",
                                ),
                            ],
                            className="form-block",
                        ),
                        html.Div(
                            [
                                html.Label("2. Dataset", className="section-label"),
                                dcc.Dropdown(
                                    id="dataset-choice",
                                    options=discover_dashboard_dataset_options(),
                                    value=discover_dashboard_datasets()[0],
                                    clearable=False,
                                    className="dash-dropdown",
                                ),
                            ],
                            className="form-block",
                        ),
                        html.Div(
                            [
                                html.Label("3. Trained model", className="section-label"),
                                dcc.Dropdown(
                                    id="model-choice",
                                    options=initial_options,
                                    value=initial_options[0]["value"] if initial_options else None,
                                    clearable=False,
                                    placeholder="Select a metric first",
                                    disabled=False,
                                    persistence=False,
                                    className="dash-dropdown model-dropdown",
                                ),
                            ],
                            className="form-block",
                        ),
                        html.Div(
                            dcc.Loading(
                                id="home-nav-loading",
                                type="circle",
                                color="#2563eb",
                                className="loading-block home-nav-loading",
                                children=html.Div(
                                    [
                                        dcc.Link(
                                            "SAE explorer",
                                            id="home-page-1-link",
                                            href="",
                                            className="confirm-button",
                                        ),
                                        dcc.Link(
                                            "Run on image",
                                            id="home-page-2-link",
                                            href="",
                                            className="confirm-button",
                                            style={"marginLeft": "10px"},
                                        ),
                                        html.Div(id="home-status", className="home-status"),
                                    ],
                                    className="action-row",
                                ),
                            ),
                        ),
                    ],
                    className="form-card",
                ),
            ]
        ),
    ],
    className="app-shell",
)


@callback(
    Output("metric-description", "children"),
    Input("metric-choice", "value"),
)
def update_metric_description(metric: str | None):
    return _metric_description_content(metric)


@callback(
    Output("model-choice", "options"),
    Output("model-choice", "value"),
    Input("metric-choice", "value"),
)
def load_models(metric_value: str | None):
    if not metric_value:
        return [], None

    metric_value = metric_value.strip().upper()
    records = discover_models_for_metric(metric_value)
    if not records:
        return [], None

    options = [
        {"label": build_model_option_label(r), "value": r.model_key}
        for r in records
    ]
    return options, records[0].model_key


@callback(
    Output("home-page-1-link", "href"),
    Output("home-page-2-link", "href"),
    Output("home-status", "children"),
    Input("metric-choice", "value"),
    Input("dataset-choice", "value"),
    Input("model-choice", "value"),
)
def update_nav_links(metric: str | None, dataset: str | None, model: str | None):
    if not model:
        return "", "", "Please select a model first."
    params = urlencode({"metric": metric, "dataset": dataset, "model": model})
    return f"/visualizations?{params}", f"/feature-maps?{params}", ""
