"""Tests des features sur signaux synthétiques."""

import numpy as np

from eeg_pipeline import config
from eeg_pipeline.features import feature_names, preprocess_signal, window_features

N_CHANNELS = len(config.CHANNELS)


def sine_window(freq_hz: float, amplitude: float = 10.0, seconds: int = config.WINDOW_SEC):
    """Fenêtre où tous les canaux portent la même sinusoïde."""
    t = np.arange(seconds * config.FS) / config.FS
    return np.tile(amplitude * np.sin(2 * np.pi * freq_hz * t)[:, None], (1, N_CHANNELS))


def test_alpha_sine_gives_dominant_alpha_power() -> None:
    features = window_features(sine_window(10.0))
    for channel in config.CHANNELS:
        powers = {band: features[f"{channel}_{band}"] for band in config.BANDS}
        assert max(powers, key=powers.get) == "alpha"


def test_theta_sine_gives_dominant_theta_power() -> None:
    features = window_features(sine_window(6.0))
    powers = {band: features[f"AF3_{band}"] for band in config.BANDS}
    assert max(powers, key=powers.get) == "theta"


def test_feature_names_match_computed_features() -> None:
    features = window_features(sine_window(10.0))
    assert len(feature_names()) == 70 + 2
    assert set(features) == {*feature_names(), "artifact_flag"}


def test_theta_alpha_ratio_sign() -> None:
    assert window_features(sine_window(6.0))["theta_alpha_ratio"] > 0
    assert window_features(sine_window(10.0))["theta_alpha_ratio"] < 0


def test_artifact_flag_on_large_amplitude() -> None:
    assert not window_features(sine_window(10.0, amplitude=20.0))["artifact_flag"]
    assert window_features(sine_window(10.0, amplitude=200.0))["artifact_flag"]


def test_preprocess_removes_offset_and_mains_noise() -> None:
    t = np.arange(30 * config.FS) / config.FS
    alpha = 10 * np.sin(2 * np.pi * 10 * t)
    mains = 10 * np.sin(2 * np.pi * config.NOTCH_HZ * t)
    raw = np.tile((4200 + alpha + mains)[:, None], (1, N_CHANNELS))
    clean = preprocess_signal(raw)
    # On ignore les bords, où les filtres ont un transitoire.
    core = slice(5 * config.FS, -5 * config.FS)
    assert abs(clean[core].mean()) < 0.5
    assert np.abs(clean[core, 0] - alpha[core]).max() < 1.5
