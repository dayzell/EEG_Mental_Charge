"""Figures Plotly du frontend : cerveau animé, jauges, signal qui défile, courbe de charge."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from eeg_pipeline.config import (
    ALERT_OFF_THRESHOLD,
    ALERT_ON_THRESHOLD,
    CHANNELS,
    FS,
    RECORDING_SEC,
)
from eeg_pipeline.live import Prediction

# Positions 2D des électrodes Emotiv EPOC (système 10-20), vue de dessus, nez en haut.
ELECTRODE_XY: dict[str, tuple[float, float]] = {
    "AF3": (-0.30, 0.82),
    "AF4": (0.30, 0.82),
    "F7": (-0.70, 0.52),
    "F8": (0.70, 0.52),
    "F3": (-0.36, 0.54),
    "F4": (0.36, 0.54),
    "FC5": (-0.60, 0.25),
    "FC6": (0.60, 0.25),
    "T7": (-0.90, 0.00),
    "T8": (0.90, 0.00),
    "P7": (-0.70, -0.52),
    "P8": (0.70, -0.52),
    "O1": (-0.28, -0.86),
    "O2": (0.28, -0.86),
}

# Palette : sombre au repos, s'illumine (orange puis jaune) quand l'activité monte.
BRAIN_COLORSCALE = [
    [0.0, "#0b1d3a"],
    [0.35, "#1f4e8c"],
    [0.5, "#3a3f5c"],
    [0.7, "#e4572e"],
    [0.85, "#ff9f1c"],
    [1.0, "#ffe66d"],
]
ZONE_GREEN, ZONE_ORANGE, ZONE_RED = "#2ecc71", "#f39c12", "#e74c3c"
TEXT_COLOR = "#e8eaf0"
BRAIN_Z_RANGE = 2.0  # échelle de couleur (écarts-types) : assez serrée pour voir bouger
# Animation Plotly entre deux valeurs : l'aiguille et les halos glissent au lieu de sauter.
# Plus courte que le rafraîchissement (0,5 s) pour ne jamais prendre de retard.
SMOOTH_TRANSITION = {"duration": 400, "easing": "cubic-in-out"}
GRID_SIZE = 70  # résolution de la carte interpolée (assez lisse, assez rapide)
IDW_POWER = 2.5  # interpolation par inverse de la distance : plus grand = taches plus nettes
SESSION_SPLIT_SEC = RECORDING_SEC  # fin du repos, début du test multitâche
SIGNAL_SCALE_PERCENTILE = 98  # amplitude de référence d'une trace, robuste aux pics isolés
SIGNAL_TRACE_HEIGHT = 0.45  # demi-hauteur d'une trace, en fraction de l'écart entre traces

_XS = np.linspace(-1.05, 1.05, GRID_SIZE)
_GRID_X, _GRID_Y = np.meshgrid(_XS, _XS)
_ELECTRODES = np.array([ELECTRODE_XY[c] for c in CHANNELS])
_OUTSIDE_HEAD = np.hypot(_GRID_X, _GRID_Y) > 1.06


def _base_layout(height: int, **kwargs: object) -> dict:
    """Mise en page commune : fond transparent, texte clair, marges serrées."""
    return {
        "height": height,
        "margin": {"l": 10, "r": 10, "t": 40, "b": 10},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": TEXT_COLOR},
        # uirevision constant : Plotly garde zoom et état entre deux rafraîchissements.
        "uirevision": "live",
        **kwargs,
    }


def _interpolate(values: np.ndarray) -> np.ndarray:
    """Carte continue du scalp à partir des 14 électrodes (inverse de la distance)."""
    dx = _GRID_X[..., None] - _ELECTRODES[:, 0]
    dy = _GRID_Y[..., None] - _ELECTRODES[:, 1]
    weights = 1.0 / (np.hypot(dx, dy) ** IDW_POWER + 1e-6)
    grid = (weights * values).sum(axis=-1) / weights.sum(axis=-1)
    grid[_OUTSIDE_HEAD] = np.nan
    return grid


def _head_shapes() -> list[dict]:
    """Contour de la tête, nez, oreilles et sillon entre les hémisphères."""
    line = {"color": "#8892b0", "width": 3}
    # Trait épais couleur fond juste au bord : masque l'escalier des pixels de la carte.
    rim = {"color": "#0e1117", "width": 14}
    return [
        {"type": "circle", "x0": -1.045, "y0": -1.045, "x1": 1.045, "y1": 1.045, "line": rim},
        {"type": "circle", "x0": -1, "y0": -1, "x1": 1, "y1": 1, "line": line},
        {"type": "path", "path": "M -0.12 0.99 L 0 1.13 L 0.12 0.99", "line": line},
        {"type": "path", "path": "M -1 0.15 Q -1.12 0 -1 -0.15", "line": line},
        {"type": "path", "path": "M 1 0.15 Q 1.12 0 1 -0.15", "line": line},
        {
            "type": "path",
            "path": "M 0 0.95 Q -0.04 0.5 0 0 Q 0.04 -0.5 0 -0.95",
            "line": {"color": "rgba(232,234,240,0.35)", "width": 2, "dash": "dot"},
        },
    ]


def brain_figure(activity: np.ndarray, title: str) -> go.Figure:
    """Vue de dessus du cerveau : carte d'activité et électrodes qui pulsent."""
    activity = np.asarray(activity, dtype=float)
    scaled = np.clip((activity + BRAIN_Z_RANGE) / (2 * BRAIN_Z_RANGE), 0, 1)  # 0 calme, 1 actif
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=_XS,
            y=_XS,
            z=_interpolate(activity),
            zmin=-BRAIN_Z_RANGE,
            zmax=BRAIN_Z_RANGE,
            zsmooth="best",
            colorscale=BRAIN_COLORSCALE,
            colorbar={"title": "activité", "thickness": 10, "len": 0.7, "tickvals": []},
            hoverinfo="skip",
        )
    )
    # Halo : grossit avec l'activité, c'est ce qui donne l'effet de pulsation.
    fig.add_trace(
        go.Scatter(
            x=_ELECTRODES[:, 0],
            y=_ELECTRODES[:, 1],
            mode="markers",
            marker={
                "size": 18 + 34 * scaled,
                "color": activity,
                "cmin": -BRAIN_Z_RANGE,
                "cmax": BRAIN_Z_RANGE,
                "colorscale": BRAIN_COLORSCALE,
                "opacity": 0.45,
            },
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=_ELECTRODES[:, 0],
            y=_ELECTRODES[:, 1],
            mode="markers+text",
            text=list(CHANNELS),
            textposition="top center",
            textfont={"size": 11, "color": TEXT_COLOR},
            marker={"size": 11, "color": "#ffffff", "line": {"color": "#0b1d3a", "width": 2}},
            customdata=activity,
            hovertemplate="%{text} : %{customdata:+.1f} σ<extra></extra>",
        )
    )
    axis = {"visible": False, "range": [-1.2, 1.2], "fixedrange": True}
    fig.update_layout(
        **_base_layout(460, title={"text": title, "x": 0.5}, transition=SMOOTH_TRANSITION),
        shapes=_head_shapes(),
        showlegend=False,
        xaxis=axis,
        yaxis={**axis, "scaleanchor": "x"},
    )
    return fig


def gauge_figure(
    value: float | None,
    title: str,
    value_range: tuple[float, float],
    steps: Sequence[tuple[float, float, str]] = (),
    number_format: str = ".2f",
) -> go.Figure:
    """Jauge à aiguille ; ``steps`` = zones colorées (début, fin, couleur)."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value if value is not None else value_range[0],
            number={"valueformat": number_format, "font": {"size": 34}},
            title={"text": title, "font": {"size": 15}},
            gauge={
                "axis": {"range": list(value_range), "tickcolor": TEXT_COLOR},
                "bar": {"color": "#e8eaf0", "thickness": 0.25},
                "bgcolor": "rgba(255,255,255,0.05)",
                "steps": [{"range": [a, b], "color": c} for a, b, c in steps],
            },
        )
    )
    fig.update_layout(
        **_base_layout(
            210, margin={"l": 25, "r": 25, "t": 50, "b": 5}, transition=SMOOTH_TRANSITION
        )
    )
    return fig


def load_steps() -> list[tuple[float, float, str]]:
    """Zones de la jauge de charge, alignées sur les seuils de l'alerte."""
    return [
        (0.0, ALERT_OFF_THRESHOLD, ZONE_GREEN),
        (ALERT_OFF_THRESHOLD, ALERT_ON_THRESHOLD, ZONE_ORANGE),
        (ALERT_ON_THRESHOLD, 1.0, ZONE_RED),
    ]


def signal_figure(signal: np.ndarray, end_sec: float) -> go.Figure:
    """Les 14 canaux filtrés des dernières secondes, empilés comme sur un électroencéphalographe."""
    n = len(signal)
    times = end_sec - (n - 1 - np.arange(n)) / FS
    spacing = 1.0
    # Échelle propre à chaque canal : un clignement sur AF3 n'écrase pas les autres traces,
    # et on évite d'écrêter le signal en plateaux.
    amplitude = np.percentile(np.abs(signal), SIGNAL_SCALE_PERCENTILE, axis=0) + 1e-6
    fig = go.Figure()
    for i, channel in enumerate(CHANNELS):
        offset = (len(CHANNELS) - 1 - i) * spacing
        fig.add_trace(
            go.Scattergl(
                x=times,
                y=SIGNAL_TRACE_HEIGHT * signal[:, i] / amplitude[i] + offset,
                mode="lines",
                line={"width": 1.2, "color": f"hsl({int(200 + 10 * i) % 360},70%,65%)"},
                name=channel,
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        **_base_layout(330, title={"text": "Signal EEG reçu (filtré 1–40 Hz)", "x": 0.01}),
        showlegend=False,
        xaxis={"title": "temps (s)", "gridcolor": "rgba(255,255,255,0.08)"},
        yaxis={
            "tickvals": [(len(CHANNELS) - 1 - i) * spacing for i in range(len(CHANNELS))],
            "ticktext": list(CHANNELS),
            "gridcolor": "rgba(255,255,255,0.04)",
            "zeroline": False,
            "fixedrange": True,
        },
    )
    return fig


def timeline_figure(predictions: Sequence[Prediction], total_sec: float) -> go.Figure:
    """Indice de charge sur toute la séance, avec la limite repos / test et les alertes."""
    times = [p.time_sec for p in predictions]
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=SESSION_SPLIT_SEC, fillcolor="#1f4e8c", opacity=0.12, line_width=0)
    fig.add_vrect(
        x0=SESSION_SPLIT_SEC, x1=total_sec, fillcolor="#e4572e", opacity=0.10, line_width=0
    )
    for start, end in _alert_spans(predictions):
        fig.add_vrect(x0=start, x1=end, fillcolor=ZONE_RED, opacity=0.25, line_width=0)
    for level, color in ((ALERT_ON_THRESHOLD, ZONE_RED), (ALERT_OFF_THRESHOLD, ZONE_ORANGE)):
        fig.add_hline(y=level, line={"color": color, "dash": "dash", "width": 1})
    fig.add_trace(
        go.Scatter(
            x=times,
            y=[p.load for p in predictions],
            mode="markers",
            marker={"size": 6, "color": "rgba(232,234,240,0.45)"},
            name="charge (fenêtre de 4 s)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=[p.smoothed for p in predictions],
            mode="lines",
            line={"width": 3, "color": "#ff9f1c", "shape": "spline"},
            name="charge lissée (30 s)",
        )
    )
    for x, label in (
        (SESSION_SPLIT_SEC / 2, "REPOS"),
        ((SESSION_SPLIT_SEC + total_sec) / 2, "TEST MULTITÂCHE"),
    ):
        fig.add_annotation(x=x, y=1.04, text=label, showarrow=False, font={"size": 12})
    fig.update_layout(
        **_base_layout(300, title={"text": "Indice de charge mentale", "x": 0.01}),
        xaxis={
            "range": [0, total_sec],
            "title": "temps (s)",
            "gridcolor": "rgba(255,255,255,0.08)",
        },
        yaxis={"range": [0, 1.08], "gridcolor": "rgba(255,255,255,0.08)", "fixedrange": True},
        legend={"orientation": "h", "y": -0.25},
    )
    return fig


def _alert_spans(predictions: Sequence[Prediction]) -> list[tuple[float, float]]:
    """Intervalles de temps pendant lesquels l'alerte était active."""
    spans, start = [], None
    for p in predictions:
        if p.alert and start is None:
            start = p.time_sec
        elif not p.alert and start is not None:
            spans.append((start, p.time_sec))
            start = None
    if start is not None:
        spans.append((start, predictions[-1].time_sec))
    return spans
