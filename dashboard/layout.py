"""Shared Dash layout fragments."""

from __future__ import annotations

from dash import dcc, html


def page_back_nav() -> html.Nav:
    return html.Nav(
        dcc.Link("← Back", href="/", className="back-link"),
        className="page-back-nav",
        **{"aria-label": "Back to home"},
    )
