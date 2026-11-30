"""Tests de la configuration : constantes et lecture des secrets."""

from pathlib import Path

import pytest

from eeg_pipeline import config


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isole chaque test des vraies variables d'environnement et du vrai .env."""
    for key in config.SETTINGS_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write_env_file(directory: Path, content: str) -> Path:
    path = directory / ".env"
    path.write_text(content, encoding="utf-8")
    return path


def test_constants_are_consistent() -> None:
    assert len(config.CHANNELS) == 14
    assert len(set(config.CHANNELS)) == 14
    assert config.FS * config.WINDOW_SEC == 512


def test_demo_subjects_are_ten_distinct_valid_ids() -> None:
    valid_ids = {f"sub{n:02d}" for n in range(1, config.N_SUBJECTS + 1)}
    assert len(set(config.DEMO_SUBJECTS)) == 10
    assert set(config.DEMO_SUBJECTS) <= valid_ids


def test_local_mode_by_default() -> None:
    settings = config.load_settings()
    assert settings.lake_mode == "local"
    assert settings.local_lake_dir == Path(config.DEFAULT_LOCAL_LAKE_DIR)


def test_r2_mode_reads_env_file(isolated_env: Path) -> None:
    env_file = write_env_file(
        isolated_env,
        "LAKE_MODE=r2\n"
        "R2_ENDPOINT_URL=https://example.r2.cloudflarestorage.com\n"
        "R2_ACCESS_KEY_ID=key\n"
        "R2_SECRET_ACCESS_KEY=secret\n"
        "R2_BUCKET=bucket\n",
    )
    settings = config.load_settings(env_file)
    assert settings.lake_mode == "r2"
    assert settings.r2_bucket == "bucket"


def test_r2_mode_without_secrets_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAKE_MODE", "r2")
    with pytest.raises(ValueError, match="R2_SECRET_ACCESS_KEY"):
        config.load_settings()


def test_environment_overrides_env_file(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    env_file = write_env_file(isolated_env, "LOCAL_LAKE_DIR=from_file\n")
    monkeypatch.setenv("LOCAL_LAKE_DIR", "from_env")
    assert config.load_settings(env_file).local_lake_dir == Path("from_env")


def test_empty_values_count_as_missing(isolated_env: Path) -> None:
    env_file = write_env_file(isolated_env, "LAKE_MODE=\nLOCAL_LAKE_DIR=\n")
    settings = config.load_settings(env_file)
    assert settings.lake_mode == "local"
    assert settings.local_lake_dir == Path(config.DEFAULT_LOCAL_LAKE_DIR)


def test_invalid_lake_mode_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAKE_MODE", "s3")
    with pytest.raises(ValueError, match="LAKE_MODE invalide"):
        config.load_settings()


def test_secret_is_hidden_from_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "super-secret")
    assert "super-secret" not in repr(config.load_settings())
