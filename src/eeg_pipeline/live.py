"""Détection de charge mentale en direct : paquets d'une seconde → indice de charge et alerte.

Sans dépendance à Streamlit : le frontend ne fait qu'afficher ce que ce module calcule.
Les features viennent de ``features.py``, exactement comme dans l'ETL.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from eeg_pipeline.config import (
    ACTIVITY_HISTORY_PACKETS,
    ACTIVITY_WINDOW_SEC,
    ALERT_OFF_THRESHOLD,
    ALERT_ON_HOLD_SEC,
    ALERT_ON_THRESHOLD,
    BANDS,
    CHANNELS,
    FS,
    LIVE_CONTEXT_SEC,
    LIVE_MARGIN_SEC,
    LOG_EPSILON,
    PACKET_SEC,
    SAMPLES_PER_WINDOW,
    SIGNAL_DISPLAY_SEC,
    SMOOTHING_SEC,
)
from eeg_pipeline.features import band_powers, preprocess_signal, window_features

ALL_BANDS = "all"  # puissance totale sur toute la plage conservée par le filtre
ACTIVITY_BANDS: tuple[str, ...] = (*BANDS, ALL_BANDS)
ACTIVITY_Z_LIMIT = 3.0  # au-delà, la couleur sature : évite qu'un artefact écrase l'échelle


@dataclass(frozen=True)
class Prediction:
    """Résultat du modèle sur une fenêtre de 4 s."""

    time_sec: float  # instant de fin de la fenêtre, depuis le début du rejeu
    condition: str
    window_id: int
    load: float  # probabilité « multitâche » : indice de charge entre 0 et 1
    smoothed: float
    alert: bool
    theta_alpha_ratio: float
    engagement_index: float
    artifact: bool


@dataclass(frozen=True)
class LiveUpdate:
    """Ce que le détecteur renvoie après chaque paquet reçu."""

    time_sec: float
    condition: str
    seq: int
    signal: np.ndarray  # dernières secondes filtrées (échantillons × canaux), pour l'affichage
    activity: dict[str, np.ndarray]  # bande -> activité normalisée (z) de chaque canal
    prediction: Prediction | None  # présente seulement quand une fenêtre se termine


class RollingMean:
    """Moyenne des valeurs reçues pendant les ``window_sec`` dernières secondes."""

    def __init__(self, window_sec: float = SMOOTHING_SEC) -> None:
        self._window_sec = window_sec
        self._values: deque[tuple[float, float]] = deque()

    def update(self, time_sec: float, value: float) -> float:
        """Ajoute une valeur et renvoie la moyenne glissante."""
        self._values.append((time_sec, value))
        while self._values[0][0] <= time_sec - self._window_sec:
            self._values.popleft()
        return float(np.mean([v for _, v in self._values]))


class OverloadAlert:
    """Alerte avec hystérésis : déclenchée après un maintien au-dessus du seuil haut."""

    def __init__(
        self,
        on_threshold: float = ALERT_ON_THRESHOLD,
        hold_sec: float = ALERT_ON_HOLD_SEC,
        off_threshold: float = ALERT_OFF_THRESHOLD,
    ) -> None:
        self._on_threshold = on_threshold
        self._hold_sec = hold_sec
        self._off_threshold = off_threshold
        self._above_since: float | None = None
        self.active = False

    def update(self, time_sec: float, smoothed: float) -> bool:
        """Met à jour l'état de l'alerte avec la charge lissée et le renvoie."""
        if self.active:
            # Deux seuils distincts : pas de clignotement quand la charge oscille vers 0,7.
            if smoothed < self._off_threshold:
                self.active = False
                self._above_since = None
            return self.active
        if smoothed > self._on_threshold:
            if self._above_since is None:
                self._above_since = time_sec
            self.active = time_sec - self._above_since >= self._hold_sec
        else:
            self._above_since = None
        return self.active


class LiveDetector:
    """Reçoit les paquets d'un casque et produit l'activité par canal et l'indice de charge."""

    def __init__(self, model: Any, feature_names: Sequence[str], fs: int = FS) -> None:
        self._model = model
        self._feature_names = list(feature_names)
        self._fs = fs
        self._smoother = RollingMean()
        self._alert = OverloadAlert()
        self._history = {band: deque(maxlen=ACTIVITY_HISTORY_PACKETS) for band in ACTIVITY_BANDS}
        self._elapsed_sec = 0.0
        self._condition: str | None = None
        self._session: list[np.ndarray] = []
        self._next_window = 0

    def push(self, condition: str, seq: int, samples: np.ndarray) -> LiveUpdate:
        """Traite un paquet d'une seconde (échantillons × canaux) d'une session."""
        if condition != self._condition:
            # Nouvel enregistrement : on ne filtre jamais à travers la coupure entre sessions.
            self._condition, self._session, self._next_window = condition, [], 0
        self._session.append(np.asarray(samples, dtype=float))
        self._elapsed_sec += PACKET_SEC
        signal = np.concatenate(self._session)
        clean, _ = self._context(signal, len(signal))
        return LiveUpdate(
            time_sec=self._elapsed_sec,
            condition=condition,
            seq=seq,
            signal=clean[-SIGNAL_DISPLAY_SEC * self._fs :],
            activity=self._activity(clean),
            prediction=self._predict_ready_window(signal),
        )

    def _context(self, signal: np.ndarray, end: int) -> tuple[np.ndarray, int]:
        """Signal filtré des dernières secondes avant ``end`` et son indice de départ."""
        start = max(0, end - LIVE_CONTEXT_SEC * self._fs)
        return preprocess_signal(signal[start:end], self._fs), start

    def _activity(self, clean: np.ndarray) -> dict[str, np.ndarray]:
        """Puissance récente de chaque canal, normalisée par rapport à son propre historique."""
        recent = clean[-ACTIVITY_WINDOW_SEC * self._fs :]
        powers = band_powers(recent, self._fs)
        log_powers = {band: np.log(p + LOG_EPSILON) for band, p in powers.items()}
        log_powers[ALL_BANDS] = np.log(sum(powers.values()) + LOG_EPSILON)
        activity = {}
        for band, log_power in log_powers.items():
            history = self._history[band]
            history.append(log_power)
            stacked = np.array(history)
            # Couleur relative : chaque électrode est comparée à elle-même, pas aux autres.
            z = (log_power - stacked.mean(axis=0)) / (stacked.std(axis=0) + LOG_EPSILON)
            activity[band] = np.clip(z, -ACTIVITY_Z_LIMIT, ACTIVITY_Z_LIMIT)
        return activity

    def _predict_ready_window(self, signal: np.ndarray) -> Prediction | None:
        """Calcule la prochaine fenêtre de 4 s dès que la marge après elle est disponible."""
        start = self._next_window * SAMPLES_PER_WINDOW
        end = start + SAMPLES_PER_WINDOW
        if len(signal) < end + LIVE_MARGIN_SEC * self._fs:
            return None
        clean, offset = self._context(signal, end + LIVE_MARGIN_SEC * self._fs)
        features = window_features(clean[start - offset : end - offset], self._fs, CHANNELS)
        row = pd.DataFrame([features])[self._feature_names]
        load = float(self._model.predict_proba(row)[0, 1])
        smoothed = self._smoother.update(self._elapsed_sec, load)
        window_id = self._next_window
        self._next_window += 1
        return Prediction(
            time_sec=self._elapsed_sec,
            condition=self._condition or "",
            window_id=window_id,
            load=load,
            smoothed=smoothed,
            alert=self._alert.update(self._elapsed_sec, smoothed),
            theta_alpha_ratio=float(features["theta_alpha_ratio"]),
            engagement_index=float(features["engagement_index"]),
            artifact=bool(features["artifact_flag"]),
        )


def replay_session(
    model: Any, feature_names: Sequence[str], packets: Iterable[tuple[str, int, np.ndarray]]
) -> list[LiveUpdate]:
    """Rejoue une séance complète, paquet par paquet, comme si elle arrivait en direct."""
    detector = LiveDetector(model, feature_names)
    return [detector.push(condition, seq, samples) for condition, seq, samples in packets]
