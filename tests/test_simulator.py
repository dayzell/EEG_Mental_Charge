"""Tests du simulateur avec un LocalSink."""

import functools
import json
from datetime import datetime, timezone

import pytest
from conftest import SYNTHETIC_SECONDS

from eeg_pipeline import config, dataset, lake
from eeg_pipeline.config import Settings
from eeg_pipeline.simulator import format_timestamp, run_simulation
from eeg_pipeline.sinks import LocalSink

START = datetime(2026, 11, 30, 16, 0, 0, tzinfo=timezone.utc)


def read_bronze_packets(settings: Settings) -> list[dict]:
    keys = lake.list_keys(settings, config.BRONZE_PREFIX)
    lines = [line for key in keys for line in lake.read_bytes(settings, key).decode().splitlines()]
    return [json.loads(line) for line in lines]


def simulate(settings: Settings, **kwargs: object) -> list:
    loader = functools.partial(dataset.load_recording, settings=settings)
    return run_simulation(
        ["sub01", "sub02"], loader, LocalSink(settings), speed=0, start_time=START, **kwargs
    )


def test_packet_count_matches_duration(lake_settings: Settings) -> None:
    reports = simulate(lake_settings)
    packets = read_bronze_packets(lake_settings)
    expected = 2 * len(config.CONDITIONS) * SYNTHETIC_SECONDS
    assert len(packets) == expected
    assert sum(r.packets for r in reports) == expected


def test_packets_follow_data_contract(lake_settings: Settings) -> None:
    simulate(lake_settings)
    packet = next(
        p
        for p in read_bronze_packets(lake_settings)
        if p["subject_id"] == "sub01" and p["condition"] == "hi" and p["seq"] == 2
    )
    assert packet["fs"] == config.FS
    assert packet["channels"] == list(config.CHANNELS)
    assert len(packet["samples"]) == config.FS
    assert all(len(row) == len(config.CHANNELS) for row in packet["samples"])
    # La session hi commence à la fin de la session lo.
    assert packet["event_time"] == "2026-11-30T16:00:08.000Z"
    assert packet["emitted_at"].endswith("Z")


def test_batches_are_partitioned_by_subject(lake_settings: Settings) -> None:
    simulate(lake_settings, batch_size=4)
    keys = lake.list_keys(lake_settings, config.BRONZE_PREFIX)
    # 6 paquets par session et lots de 4 : 2 fichiers par session, 4 sessions.
    assert len(keys) == 8
    assert all("/subject_id=sub0" in key and key.endswith(".jsonl") for key in keys)


def test_duplicate_rate_resends_packets(lake_settings: Settings) -> None:
    reports = simulate(lake_settings, duplicate_rate=1.0, seed=1)
    packets = read_bronze_packets(lake_settings)
    unique = {(p["subject_id"], p["condition"], p["seq"]) for p in packets}
    assert len(packets) == 2 * len(unique)
    assert sum(r.duplicates for r in reports) == len(unique)


def test_invalid_parameters_are_rejected(lake_settings: Settings) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        simulate(lake_settings, batch_size=0)


def test_timestamp_format() -> None:
    assert format_timestamp(START) == "2026-11-30T16:00:00.000Z"
