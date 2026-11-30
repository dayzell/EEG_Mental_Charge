"""Fixtures partagées : un mini data lake local rempli de faux fichiers STEW."""

from pathlib import Path

import numpy as np
import pytest

from eeg_pipeline import config
from eeg_pipeline.config import Settings

SYNTHETIC_SECONDS = 6  # enregistrements courts : tests rapides
MISSING_RATINGS = (5, 24, 42)


def write_recording(path: Path, n_samples: int, rng: np.random.Generator) -> None:
    """Écrit un faux enregistrement au format STEW (espaces, offset typique Emotiv)."""
    signal = 4200.0 + rng.normal(0.0, 10.0, size=(n_samples, len(config.CHANNELS)))
    np.savetxt(path, signal, fmt="%.4f", delimiter=" ")


@pytest.fixture
def lake_settings(tmp_path: Path) -> Settings:
    """Settings en mode local pointant sur un lake contenant sub01 et sub02."""
    raw_dir = tmp_path / config.RAW_PREFIX
    raw_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for subject in ("sub01", "sub02"):
        for condition in config.CONDITIONS:
            write_recording(
                raw_dir / f"{subject}_{condition}.txt", SYNTHETIC_SECONDS * config.FS, rng
            )
    lines = [f"{n}, 2, 7" for n in range(1, config.N_SUBJECTS + 1) if n not in MISSING_RATINGS]
    (raw_dir / config.RATINGS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Settings(lake_mode="local", local_lake_dir=tmp_path)
