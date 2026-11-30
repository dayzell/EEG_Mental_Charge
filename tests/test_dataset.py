"""Tests de la lecture des fichiers STEW."""

import pandas as pd
import pytest
from conftest import MISSING_RATINGS, SYNTHETIC_SECONDS

from eeg_pipeline import config, dataset
from eeg_pipeline.config import Settings


def test_load_recording_has_named_channels(lake_settings: Settings) -> None:
    frame = dataset.load_recording("sub01", "hi", lake_settings)
    assert list(frame.columns) == list(config.CHANNELS)
    assert len(frame) == SYNTHETIC_SECONDS * config.FS


def test_load_recording_rejects_unknown_condition(lake_settings: Settings) -> None:
    with pytest.raises(ValueError, match="Condition inconnue"):
        dataset.load_recording("sub01", "medium", lake_settings)


def test_load_recording_rejects_wrong_column_count(lake_settings: Settings) -> None:
    path = lake_settings.local_lake_dir / dataset.recording_key("sub03", "lo")
    path.write_text("1 2 3\n4 5 6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="colonnes"):
        dataset.load_recording("sub03", "lo", lake_settings)


def test_load_ratings_marks_missing_subjects(lake_settings: Settings) -> None:
    ratings = dataset.load_ratings(lake_settings)
    assert len(ratings) == config.N_SUBJECTS
    missing = ratings.loc[ratings["rating_test"].isna(), "subject_id"].tolist()
    assert missing == [dataset.subject_id(n) for n in MISSING_RATINGS]
    assert ratings.loc[ratings["subject_id"] == "sub01", "rating_test"].item() == 7
    assert isinstance(ratings["rating_rest"].dtype, pd.Int64Dtype)


def test_train_subjects_exclude_demo_subjects() -> None:
    train = dataset.train_subject_ids()
    assert not set(train) & set(config.DEMO_SUBJECTS)
    assert len(train) + len(config.DEMO_SUBJECTS) == config.N_SUBJECTS


def test_upload_stew_flattens_and_normalizes_names(lake_settings: Settings, tmp_path) -> None:
    source = tmp_path / "download" / "STEW Dataset"
    source.mkdir(parents=True)
    (source / "SUB7_HI.txt").write_text("1 2\n", encoding="utf-8")
    (source / "ratings.txt").write_text("7, 2, 8\n", encoding="utf-8")
    (source / "readme.txt").write_text("ignoré", encoding="utf-8")
    keys = dataset.upload_stew(tmp_path / "download", lake_settings)
    assert keys == [f"{config.RAW_PREFIX}/ratings.txt", f"{config.RAW_PREFIX}/sub07_hi.txt"]


def test_upload_stew_fails_without_files(lake_settings: Settings, tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        dataset.upload_stew(tmp_path / "empty", lake_settings)
