"""Tests de l'entraînement sur une table gold synthétique."""

import numpy as np
import pandas as pd
import pytest

from eeg_pipeline import config, dataset
from eeg_pipeline.config import Settings
from eeg_pipeline.train import (
    load_model,
    save_model,
    select_features,
    split_train_demo,
    train_and_evaluate,
)

WINDOWS_PER_SESSION = 10


@pytest.fixture
def synthetic_gold() -> pd.DataFrame:
    """Gold factice où la multitâche augmente légèrement toutes les features."""
    rng = np.random.default_rng(0)
    features = select_features()
    rows = []
    for subject in dataset.all_subject_ids():
        for label in (0, 1):
            values = rng.normal(0.8 * label, 1.0, size=(WINDOWS_PER_SESSION, len(features)))
            frame = pd.DataFrame(values, columns=features)
            frame["subject_id"] = subject
            frame["label"] = label
            frame["rating"] = pd.NA if subject == "sub05" else 2 + 5 * label
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def test_select_features_exclusions() -> None:
    assert len(select_features()) == 72
    without_frontal = select_features(exclude_channels=config.FRONTAL_CHANNELS)
    assert not any(name.startswith("AF3_") for name in without_frontal)
    assert "theta_alpha_ratio" not in without_frontal
    without_gamma = select_features(exclude_bands=("gamma",))
    assert not any(name.endswith("_gamma") for name in without_gamma)
    assert "engagement_index" in without_gamma


def test_demo_subjects_never_in_train(synthetic_gold: pd.DataFrame) -> None:
    train, demo = split_train_demo(synthetic_gold)
    assert not set(train["subject_id"]) & set(config.DEMO_SUBJECTS)
    assert set(demo["subject_id"]) == set(config.DEMO_SUBJECTS)


def test_training_beats_baseline(synthetic_gold: pd.DataFrame) -> None:
    result = train_and_evaluate(synthetic_gold)
    scores = result.cv_summary.set_index("model")["auc_mean"]
    assert scores["baseline"] == pytest.approx(0.5)
    assert scores["lightgbm"] > 0.8
    assert result.demo_scores["auc"] > 0.8
    assert set(result.demo_subject_auc["subject_id"]) == set(config.DEMO_SUBJECTS)
    assert not set(result.metadata["train_subjects"]) & set(config.DEMO_SUBJECTS)


def test_model_round_trip(lake_settings: Settings, synthetic_gold: pd.DataFrame) -> None:
    result = train_and_evaluate(synthetic_gold)
    save_model(lake_settings, result.model, result.metadata)
    model, metadata = load_model(lake_settings)
    assert metadata["features"] == result.metadata["features"]
    sample = synthetic_gold[metadata["features"]].head(3)
    np.testing.assert_allclose(model.predict_proba(sample), result.model.predict_proba(sample))
