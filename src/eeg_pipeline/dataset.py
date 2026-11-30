"""Lecture des fichiers STEW (enregistrements EEG et notes de charge ressentie)."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import pandas as pd

from eeg_pipeline import lake
from eeg_pipeline.config import (
    CHANNELS,
    CONDITIONS,
    DEMO_SUBJECTS,
    N_SUBJECTS,
    RATINGS_FILE,
    RAW_PREFIX,
    RECORDING_FILE_TEMPLATE,
    RECORDING_SAMPLES,
    Settings,
    load_settings,
)

logger = logging.getLogger(__name__)

# Séparateur tolérant : espaces, tabulations ou virgules selon la version du fichier.
_SEPARATOR = r"[\s,]+"
_RECORDING_NAME = re.compile(r"^sub(\d{1,2})_(lo|hi)\.txt$", re.IGNORECASE)


def find_stew_files(source_dir: Path) -> dict[str, Path]:
    """Repère les fichiers STEW dans un dossier (sous-dossiers compris), noms normalisés."""
    found: dict[str, Path] = {}
    for path in sorted(source_dir.rglob("*.txt")):
        match = _RECORDING_NAME.match(path.name)
        if match:
            name = RECORDING_FILE_TEMPLATE.format(
                subject_id=subject_id(int(match.group(1))), condition=match.group(2).lower()
            )
        elif path.name.lower() == RATINGS_FILE:
            name = RATINGS_FILE
        else:
            continue
        # Une archive peut contenir deux copies du dataset : on garde la première, on prévient.
        if name in found:
            logger.warning("Fichier en double ignoré : %s", path)
            continue
        found[name] = path
    return found


def upload_stew(source_dir: Path, settings: Settings | None = None) -> list[str]:
    """Dépose les fichiers STEW d'un dossier local sous raw/stew/ ; renvoie les clés écrites."""
    settings = settings or load_settings()
    files = find_stew_files(source_dir)
    expected = {
        RECORDING_FILE_TEMPLATE.format(subject_id=s, condition=c)
        for s in all_subject_ids()
        for c in CONDITIONS
    } | {RATINGS_FILE}
    if not files:
        raise FileNotFoundError(f"Aucun fichier STEW trouvé dans {source_dir}")
    missing = sorted(expected - files.keys())
    if missing:
        logger.warning("%d fichiers STEW absents : %s", len(missing), ", ".join(missing[:10]))
    return lake.upload_files(settings, files, RAW_PREFIX)


def subject_id(number: int) -> str:
    """Identifiant d'un sujet à partir de son numéro (5 -> 'sub05')."""
    return f"sub{number:02d}"


def all_subject_ids() -> list[str]:
    """Les 48 identifiants de sujets STEW."""
    return [subject_id(n) for n in range(1, N_SUBJECTS + 1)]


def train_subject_ids() -> list[str]:
    """Sujets utilisables pour l'entraînement (tous sauf les sujets de démo)."""
    return [s for s in all_subject_ids() if s not in DEMO_SUBJECTS]


def recording_key(subject: str, condition: str) -> str:
    """Clé dans le lake du fichier brut d'un enregistrement."""
    return f"{RAW_PREFIX}/{RECORDING_FILE_TEMPLATE.format(subject_id=subject, condition=condition)}"


def load_recording(subject: str, condition: str, settings: Settings | None = None) -> pd.DataFrame:
    """Charge un enregistrement STEW : une ligne par échantillon, une colonne par canal."""
    if condition not in CONDITIONS:
        raise ValueError(f"Condition inconnue : {condition!r} (attendu : {CONDITIONS})")
    settings = settings or load_settings()
    raw = lake.read_bytes(settings, recording_key(subject, condition))
    frame = pd.read_csv(io.BytesIO(raw), sep=_SEPARATOR, header=None, engine="python", dtype=float)
    # Une ligne terminée par un séparateur crée une colonne vide en trop.
    frame = frame.dropna(axis=1, how="all")
    if frame.shape[1] != len(CHANNELS):
        raise ValueError(
            f"{subject}_{condition} : {frame.shape[1]} colonnes, {len(CHANNELS)} attendues"
        )
    if len(frame) != RECORDING_SAMPLES:
        logger.warning(
            "%s_%s : %d échantillons au lieu de %d",
            subject,
            condition,
            len(frame),
            RECORDING_SAMPLES,
        )
    frame.columns = list(CHANNELS)
    return frame


def load_ratings(settings: Settings | None = None) -> pd.DataFrame:
    """Notes de charge ressentie (1 à 9) pour les 48 sujets ; manquantes = <NA>."""
    settings = settings or load_settings()
    raw = lake.read_bytes(settings, f"{RAW_PREFIX}/{RATINGS_FILE}")
    parsed = pd.read_csv(
        io.BytesIO(raw),
        sep=_SEPARATOR,
        header=None,
        engine="python",
        names=["subject_number", "rating_rest", "rating_test"],
    ).dropna(subset=["subject_number"])
    parsed["subject_id"] = parsed["subject_number"].astype(int).map(subject_id)
    # On part de la liste complète des sujets pour que les absents apparaissent en <NA>.
    ratings = pd.DataFrame({"subject_id": all_subject_ids()}).merge(
        parsed[["subject_id", "rating_rest", "rating_test"]], on="subject_id", how="left"
    )
    for column in ("rating_rest", "rating_test"):
        ratings[column] = ratings[column].astype("Int64")
    missing = ratings.loc[ratings["rating_test"].isna(), "subject_id"].tolist()
    if missing:
        logger.info("Notes manquantes pour : %s", ", ".join(missing))
    return ratings
