"""Prétraitement du signal et features d'une fenêtre EEG, en numpy/scipy pur.

Sans dépendance à Spark : les mêmes fonctions servent à l'ETL, à l'entraînement et
plus tard à l'inférence en direct, ce qui garantit des features identiques partout.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch

from eeg_pipeline.config import (
    ARTIFACT_PTP_UV,
    BANDPASS_HZ,
    BANDS,
    CHANNELS,
    FILTER_ORDER,
    FRONTAL_CHANNELS,
    FS,
    LOG_EPSILON,
    NOTCH_HZ,
    NOTCH_QUALITY,
    POSTERIOR_CHANNELS,
    WELCH_SEGMENT_SEC,
)

DERIVED_FEATURES: tuple[str, ...] = ("theta_alpha_ratio", "engagement_index")


def band_feature_name(channel: str, band: str) -> str:
    """Nom de la feature de puissance d'un canal dans une bande (ex. 'AF3_alpha')."""
    return f"{channel}_{band}"


def feature_names(channels: Sequence[str] = CHANNELS) -> list[str]:
    """Liste ordonnée des features calculées par ``window_features`` (hors artifact_flag)."""
    bands = [band_feature_name(c, b) for c in channels for b in BANDS]
    return [*bands, *DERIVED_FEATURES]


def preprocess_signal(signal: np.ndarray, fs: int = FS) -> np.ndarray:
    """Retire l'offset, filtre 1–40 Hz et coupe le 50 Hz (échantillons × canaux)."""
    # La médiane résiste mieux que la moyenne aux pics d'artefacts pour estimer l'offset.
    centered = signal - np.median(signal, axis=0)
    sos = butter(FILTER_ORDER, BANDPASS_HZ, btype="bandpass", fs=fs, output="sos")
    # filtfilt (aller-retour) : pas de déphasage, important pour comparer les canaux.
    filtered = sosfiltfilt(sos, centered, axis=0)
    b, a = iirnotch(NOTCH_HZ, NOTCH_QUALITY, fs=fs)
    return filtfilt(b, a, filtered, axis=0)


def band_powers(signal: np.ndarray, fs: int = FS) -> dict[str, np.ndarray]:
    """Puissance linéaire par bande pour chaque canal (méthode de Welch)."""
    freqs, psd = welch(signal, fs=fs, nperseg=fs * WELCH_SEGMENT_SEC, axis=0)
    powers = {}
    for band, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        powers[band] = psd[mask].sum(axis=0)
    return powers


def window_features(
    window: np.ndarray,
    fs: int = FS,
    channels: Sequence[str] = CHANNELS,
    artifact_threshold_uv: float = ARTIFACT_PTP_UV,
) -> dict[str, float | bool]:
    """Features d'une fenêtre prétraitée (échantillons × canaux) : 70 puissances + indices."""
    powers = band_powers(window, fs)
    # Échelle log : les puissances EEG varient sur plusieurs ordres de grandeur.
    log_powers = {band: np.log(p + LOG_EPSILON) for band, p in powers.items()}
    index = {channel: i for i, channel in enumerate(channels)}
    features = {
        band_feature_name(channel, band): float(log_powers[band][i])
        for channel, i in index.items()
        for band in BANDS
    }
    frontal = [index[c] for c in FRONTAL_CHANNELS]
    posterior = [index[c] for c in POSTERIOR_CHANNELS]
    # Le theta frontal monte et l'alpha postérieur baisse avec la charge : la différence
    # des log combine les deux effets.
    features["theta_alpha_ratio"] = float(
        np.log(powers["theta"][frontal].mean() + LOG_EPSILON)
        - np.log(powers["alpha"][posterior].mean() + LOG_EPSILON)
    )
    alpha, theta, beta = (powers[b].mean() for b in ("alpha", "theta", "beta"))
    features["engagement_index"] = float(beta / (alpha + theta + LOG_EPSILON))
    features["artifact_flag"] = bool(np.ptp(window, axis=0).max() > artifact_threshold_uv)
    return features
