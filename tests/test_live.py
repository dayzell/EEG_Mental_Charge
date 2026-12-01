"""Tests du moteur de détection en direct, avec un faux modèle."""

import numpy as np
import pandas as pd
import pytest

from eeg_pipeline import config
from eeg_pipeline.features import feature_names
from eeg_pipeline.live import (
    ACTIVITY_BANDS,
    LiveDetector,
    OverloadAlert,
    RollingMean,
    replay_session,
)

PACKETS_PER_SESSION = config.RECORDING_SEC


class ConstantModel:
    """Faux modèle : renvoie toujours la même probabilité et garde les lignes reçues."""

    def __init__(self, load: float) -> None:
        self.load = load
        self.rows: list[pd.DataFrame] = []

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        self.rows.append(rows)
        return np.array([[1 - self.load, self.load]] * len(rows))


def replay(detector: LiveDetector, condition: str, n_packets: int) -> list:
    """Envoie ``n_packets`` paquets de bruit + offset Emotiv au détecteur."""
    rng = np.random.default_rng(0)
    shape = (config.SAMPLES_PER_PACKET, len(config.CHANNELS))
    return [
        detector.push(condition, seq, 4200 + rng.normal(0, 10, size=shape))
        for seq in range(n_packets)
    ]


def test_one_prediction_every_window_like_gold() -> None:
    detector = LiveDetector(ConstantModel(0.3), feature_names())
    updates = replay(detector, "lo", PACKETS_PER_SESSION)
    predictions = [u.prediction for u in updates if u.prediction]
    # Même découpage que l'ETL : 37 fenêtres complètes de 4 s dans 150 s.
    assert len(predictions) == 37
    assert [p.window_id for p in predictions] == list(range(37))
    # Première fenêtre (0–4 s) calculable dès que la marge de 2 s est reçue.
    assert updates[5].prediction is not None and updates[4].prediction is None


def test_model_receives_features_in_training_order() -> None:
    model = ConstantModel(0.3)
    replay(LiveDetector(model, feature_names()), "lo", 8)
    assert list(model.rows[0].columns) == feature_names()
    assert model.rows[0].notna().all().all()


def test_new_session_restarts_windows() -> None:
    detector = LiveDetector(ConstantModel(0.3), feature_names())
    replay(detector, "lo", 10)
    updates = replay(detector, "hi", 6)
    first = next(u.prediction for u in updates if u.prediction)
    assert first.condition == "hi" and first.window_id == 0
    assert updates[-1].time_sec == 16


def test_activity_is_normalized_and_clipped() -> None:
    updates = replay(LiveDetector(ConstantModel(0.3), feature_names()), "lo", 20)
    activity = updates[-1].activity
    assert set(activity) == set(ACTIVITY_BANDS)
    assert all(a.shape == (len(config.CHANNELS),) for a in activity.values())
    assert all(np.abs(a).max() <= 3.0 for a in activity.values())


def test_high_load_triggers_alert_after_hold() -> None:
    updates = replay(LiveDetector(ConstantModel(0.9), feature_names()), "hi", 100)
    alerts = [(p.time_sec, p.alert) for u in updates if (p := u.prediction)]
    first_alert = next(t for t, alert in alerts if alert)
    # Au-dessus de 0,7 dès la première fenêtre (t = 6 s), alerte 60 s plus tard.
    assert first_alert == pytest.approx(6 + config.ALERT_ON_HOLD_SEC, abs=config.WINDOW_SEC)


def test_rolling_mean_forgets_old_values() -> None:
    mean = RollingMean(window_sec=10)
    assert mean.update(0, 1.0) == 1.0
    assert mean.update(5, 0.0) == 0.5
    assert mean.update(12, 0.0) == 0.0


def test_alert_hysteresis() -> None:
    alert = OverloadAlert(on_threshold=0.7, hold_sec=60, off_threshold=0.5)
    assert not alert.update(0, 0.8)
    assert not alert.update(30, 0.8)
    assert not alert.update(40, 0.6)  # retombé sous 0,7 : le compteur repart de zéro
    assert not alert.update(50, 0.8)
    assert alert.update(110, 0.8)
    assert alert.update(120, 0.6)  # entre 0,5 et 0,7 : l'alerte tient
    assert not alert.update(130, 0.4)


def test_update_carries_recent_filtered_signal() -> None:
    updates = replay(LiveDetector(ConstantModel(0.3), feature_names()), "lo", 8)
    assert updates[0].signal.shape == (config.FS, len(config.CHANNELS))
    tail = updates[-1].signal
    assert tail.shape == (config.SIGNAL_DISPLAY_SEC * config.FS, len(config.CHANNELS))
    # Filtré : l'offset d'environ 4 200 µV a disparu.
    assert abs(tail.mean()) < 5


def test_replay_session_matches_packet_by_packet() -> None:
    rng = np.random.default_rng(1)
    shape = (config.SAMPLES_PER_PACKET, len(config.CHANNELS))
    packets = [("lo", seq, 4200 + rng.normal(0, 10, size=shape)) for seq in range(10)]
    updates = replay_session(ConstantModel(0.4), feature_names(), packets)
    assert [u.seq for u in updates] == list(range(10))
    assert sum(u.prediction is not None for u in updates) == 2
