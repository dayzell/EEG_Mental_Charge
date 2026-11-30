"""Entraînement et évaluation du classifieur repos / multitâche à partir de la table gold.

La probabilité prédite « multitâche » sert d'indice de charge mentale entre 0 et 1.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_pipeline import lake
from eeg_pipeline.config import (
    BANDS,
    CHANNELS,
    CV_FOLDS,
    DEMO_SUBJECTS,
    FRONTAL_CHANNELS,
    LGBM_PARAMS,
    LOGREG_MAX_ITER,
    MODEL_VERSION,
    MODELS_PREFIX,
    POSTERIOR_CHANNELS,
    RANDOM_SEED,
    Settings,
)
from eeg_pipeline.features import band_feature_name

logger = logging.getLogger(__name__)

LABEL = "label"
GROUP = "subject_id"
DECISION_THRESHOLD = 0.5
FINAL_MODEL = "lightgbm"

# Entrées des indices dérivés : ils sont retirés dès qu'une de leurs entrées est exclue.
_DERIVED_INPUTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "theta_alpha_ratio": ((*FRONTAL_CHANNELS, *POSTERIOR_CHANNELS), ("theta", "alpha")),
    "engagement_index": (CHANNELS, ("alpha", "theta", "beta")),
}


@dataclass(frozen=True)
class TrainingResult:
    """Résultats d'un entraînement complet."""

    cv_summary: pd.DataFrame  # une ligne par modèle : moyenne et écart-type des scores
    cv_subject_auc: pd.DataFrame  # AUC par sujet d'entraînement (prédictions hors pli)
    demo_scores: dict[str, float]
    demo_subject_auc: pd.DataFrame
    model: Any
    metadata: dict[str, Any]


def select_features(
    exclude_channels: Sequence[str] = (), exclude_bands: Sequence[str] = ()
) -> list[str]:
    """Features utilisées par le modèle, avec exclusion possible de canaux ou de bandes."""
    channels = [c for c in CHANNELS if c not in exclude_channels]
    bands = [b for b in BANDS if b not in exclude_bands]
    selected = [band_feature_name(c, b) for c in channels for b in bands]
    for name, (inputs_channels, inputs_bands) in _DERIVED_INPUTS.items():
        if not set(inputs_channels) & set(exclude_channels) and not (
            set(inputs_bands) & set(exclude_bands)
        ):
            selected.append(name)
    return selected


def build_models() -> dict[str, Any]:
    """Modèles comparés : référence naïve, régression logistique, LightGBM."""
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        # Le StandardScaler est dans le pipeline : appris sur le pli d'entraînement seulement.
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=LOGREG_MAX_ITER)
        ),
        FINAL_MODEL: LGBMClassifier(random_state=RANDOM_SEED, verbose=-1, **LGBM_PARAMS),
    }


def split_train_demo(gold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare les fenêtres des sujets d'entraînement et celles des sujets de démo."""
    is_demo = gold[GROUP].isin(DEMO_SUBJECTS)
    return gold.loc[~is_demo].reset_index(drop=True), gold.loc[is_demo].reset_index(drop=True)


def prepare_gold(gold: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Vérifie la table gold et écarte les fenêtres aux features manquantes."""
    missing_columns = [c for c in (*features, LABEL, GROUP) if c not in gold.columns]
    if missing_columns:
        raise ValueError(f"Colonnes absentes de gold : {missing_columns}")
    incomplete = gold[list(features)].isna().any(axis=1)
    if incomplete.any():
        logger.warning("%d fenêtres écartées (features manquantes)", int(incomplete.sum()))
    if "rating" in gold.columns:
        # La note n'est pas utilisée par la tâche binaire : on la garde absente, sans imputer.
        logger.info("%d fenêtres sans note (sujets 5, 24, 42)", int(gold["rating"].isna().sum()))
    return gold.loc[~incomplete].reset_index(drop=True)


def _scores(labels: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """AUC et précision équilibrée d'un jeu de prédictions."""
    return {
        "auc": float(roc_auc_score(labels, proba)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, proba >= DECISION_THRESHOLD)),
    }


def per_subject_auc(frame: pd.DataFrame, proba_column: str = "proba") -> pd.DataFrame:
    """AUC calculée séparément pour chaque sujet (repos vs multitâche du même sujet)."""
    rows = [
        {GROUP: subject, "auc": roc_auc_score(group[LABEL], group[proba_column])}
        for subject, group in frame.groupby(GROUP)
        if group[LABEL].nunique() == 2
    ]
    return pd.DataFrame(rows, columns=[GROUP, "auc"])


def cross_validate(
    train: pd.DataFrame, features: Sequence[str], models: dict[str, Any] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validation croisée par sujet ; renvoie le résumé et les prédictions hors pli."""
    models = models or build_models()
    x, y, groups = train[list(features)], train[LABEL].to_numpy(), train[GROUP].to_numpy()
    fold_scores = []
    oof = train[[GROUP, LABEL]].copy()
    for name, model in models.items():
        oof[name] = np.nan
        splits = GroupKFold(n_splits=CV_FOLDS).split(x, y, groups)
        for fold, (fit_idx, test_idx) in enumerate(splits):
            fitted = clone(model).fit(x.iloc[fit_idx], y[fit_idx])
            proba = fitted.predict_proba(x.iloc[test_idx])[:, 1]
            oof.loc[test_idx, name] = proba
            fold_scores.append({"model": name, "fold": fold, **_scores(y[test_idx], proba)})
    summary = (
        pd.DataFrame(fold_scores)
        .groupby("model", sort=False)[["auc", "balanced_accuracy"]]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index(), oof


def evaluate_on_demo(
    model: Any, demo: pd.DataFrame, features: Sequence[str]
) -> tuple[dict[str, float], pd.DataFrame]:
    """Scores globaux et AUC par sujet sur les sujets de démo, jamais vus à l'entraînement."""
    scored = demo[[GROUP, LABEL]].copy()
    scored["proba"] = model.predict_proba(demo[list(features)])[:, 1]
    return _scores(scored[LABEL].to_numpy(), scored["proba"].to_numpy()), per_subject_auc(scored)


def train_and_evaluate(gold: pd.DataFrame, features: Sequence[str] | None = None) -> TrainingResult:
    """Compare les modèles en validation croisée, entraîne LightGBM et l'évalue sur la démo."""
    features = list(features or select_features())
    train, demo = split_train_demo(prepare_gold(gold, features))
    # Garde-fou : un sujet de démo dans l'entraînement fausserait toute l'évaluation.
    if set(train[GROUP]) & set(DEMO_SUBJECTS):
        raise RuntimeError("Des sujets de démo se trouvent dans le jeu d'entraînement")
    cv_summary, oof = cross_validate(train, features)
    cv_subject_auc = per_subject_auc(oof, proba_column=FINAL_MODEL)
    model = build_models()[FINAL_MODEL].fit(train[features], train[LABEL])
    demo_scores, demo_subject_auc = (
        evaluate_on_demo(model, demo, features) if len(demo) else ({}, per_subject_auc(demo))
    )
    metadata = {
        "version": MODEL_VERSION,
        "model": FINAL_MODEL,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": features,
        "params": LGBM_PARAMS,
        "decision_threshold": DECISION_THRESHOLD,
        "cv_folds": CV_FOLDS,
        "cv_scores": cv_summary.to_dict(orient="records"),
        "demo_scores": demo_scores,
        "train_subjects": sorted(train[GROUP].unique().tolist()),
        "demo_subjects": sorted(demo[GROUP].unique().tolist()),
        "n_train_windows": len(train),
    }
    return TrainingResult(
        cv_summary, cv_subject_auc, demo_scores, demo_subject_auc, model, metadata
    )


def save_model(
    settings: Settings, model: Any, metadata: dict[str, Any], version: str = MODEL_VERSION
) -> list[str]:
    """Enregistre le modèle (joblib) et ses métadonnées JSON sous ``models/<version>/``."""
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    model_key = f"{MODELS_PREFIX}/{version}/model.joblib"
    metadata_key = f"{MODELS_PREFIX}/{version}/metadata.json"
    lake.write_bytes(settings, model_key, buffer.getvalue())
    lake.write_bytes(
        settings, metadata_key, json.dumps(metadata, indent=2, ensure_ascii=False).encode()
    )
    return [model_key, metadata_key]


def load_model(settings: Settings, version: str = MODEL_VERSION) -> tuple[Any, dict[str, Any]]:
    """Recharge un modèle enregistré et ses métadonnées."""
    raw_model = lake.read_bytes(settings, f"{MODELS_PREFIX}/{version}/model.joblib")
    model = joblib.load(io.BytesIO(raw_model))
    metadata = json.loads(lake.read_bytes(settings, f"{MODELS_PREFIX}/{version}/metadata.json"))
    return model, metadata
