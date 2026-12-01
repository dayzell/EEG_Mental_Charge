"""Lecteur côté navigateur : la séance est calculée en Python, puis rejouée en JavaScript.

Streamlit ne redessine donc rien pendant la lecture : Plotly met à jour les graphiques
sur place, sans clignotement.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from eeg_pipeline.config import (
    ALERT_OFF_THRESHOLD,
    ALERT_ON_HOLD_SEC,
    ALERT_ON_THRESHOLD,
    CHANNELS,
    DEMO_SUBJECTS,
    FS,
    RECORDING_SEC,
    SAMPLES_PER_PACKET,
    SIGNAL_DISPLAY_SEC,
)
from eeg_pipeline.live import LiveUpdate

TEMPLATE = Path(__file__).with_name("player.html")
LOGO = Path(__file__).with_name("assets") / "pensor_logo.png"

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
SIGNAL_DECIMATION = 2  # 64 Hz suffisent à l'œil et divisent par deux le volume envoyé
# Plages des jauges : percentiles 2–98 % observés sur les 48 sujets de STEW.
THETA_ALPHA_RANGE = (-2.0, 7.0)
ENGAGEMENT_RANGE = (0.0, 1.0)
ROUNDING = 2  # décimales envoyées au navigateur : assez pour l'affichage, JSON plus léger


def _signal_stream(updates: Sequence[LiveUpdate]) -> list[list[float]]:
    """Signal filtré continu par canal : la dernière seconde reçue à chaque paquet."""
    newest = np.concatenate([u.signal[-SAMPLES_PER_PACKET:] for u in updates])
    decimated = newest[::SIGNAL_DECIMATION]
    return np.round(decimated.T, 1).tolist()


def build_payload(updates: Sequence[LiveUpdate], subject: str, metadata: dict) -> dict:
    """Toutes les données d'une séance, prêtes à être rejouées par le navigateur."""
    bands = list(updates[0].activity)
    return {
        "subject": subject,
        "subjects": list(DEMO_SUBJECTS),
        "channels": list(CHANNELS),
        "electrodes": [ELECTRODE_XY[c] for c in CHANNELS],
        "times": [u.time_sec for u in updates],
        "conditions": [u.condition for u in updates],
        "activity": {
            band: np.round([u.activity[band] for u in updates], ROUNDING).tolist() for band in bands
        },
        "signal": _signal_stream(updates),
        "signal_fs": FS // SIGNAL_DECIMATION,
        "signal_window_sec": SIGNAL_DISPLAY_SEC,
        "predictions": [
            {
                "t": p.time_sec,
                "condition": p.condition,
                "load": round(p.load, 3),
                "smoothed": round(p.smoothed, 3),
                "alert": p.alert,
                "theta_alpha": round(p.theta_alpha_ratio, ROUNDING),
                "engagement": round(p.engagement_index, ROUNDING),
            }
            for u in updates
            if (p := u.prediction)
        ],
        "session_split_sec": RECORDING_SEC,
        "total_sec": updates[-1].time_sec,
        "thresholds": {
            "on": ALERT_ON_THRESHOLD,
            "off": ALERT_OFF_THRESHOLD,
            "hold": ALERT_ON_HOLD_SEC,
        },
        "ranges": {"theta_alpha": THETA_ALPHA_RANGE, "engagement": ENGAGEMENT_RANGE},
        "model": {"name": metadata["model"], "version": metadata["version"]},
    }


def render_player(payload: dict) -> str:
    """Page HTML autonome du lecteur, données intégrées."""
    # « </ » échappé : une donnée ne doit jamais pouvoir fermer la balise <script>.
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    # Logo intégré en data URI : l'iframe n'a pas accès aux fichiers du dépôt.
    logo = "data:image/png;base64," + base64.b64encode(LOGO.read_bytes()).decode()
    html = TEMPLATE.read_text(encoding="utf-8").replace("__LOGO__", logo)
    return html.replace("__PAYLOAD__", data)
