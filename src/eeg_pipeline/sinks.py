"""Destinations du simulateur : un sink reçoit des lots de paquets et les persiste.

Le simulateur ne connaît que le protocole ``Sink`` : on peut passer d'un dossier local
à R2 (et plus tard à Kafka) sans le modifier.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Sequence
from typing import Any, Protocol

from eeg_pipeline import lake
from eeg_pipeline.config import BRONZE_PREFIX, Settings

logger = logging.getLogger(__name__)

Packet = dict[str, Any]


class Sink(Protocol):
    """Destination d'un lot de paquets d'un même sujet."""

    def write_batch(self, packets: Sequence[Packet]) -> str:
        """Persiste un lot et renvoie son identifiant (clé du fichier écrit)."""
        ...


def bronze_key(packets: Sequence[Packet]) -> str:
    """Clé bronze d'un lot : partition par date d'ingestion puis par sujet."""
    first, last = packets[0], packets[-1]
    ingestion_date = first["emitted_at"][:10]
    # Suffixe aléatoire : un lot rejoué ne doit pas écraser le précédent (bronze = tel que reçu).
    name = f"{first['condition']}_seq{first['seq']:04d}-{last['seq']:04d}_{uuid.uuid4().hex[:8]}"
    return f"{BRONZE_PREFIX}/date={ingestion_date}/subject_id={first['subject_id']}/{name}.jsonl"


def to_json_lines(packets: Sequence[Packet]) -> bytes:
    """Sérialise un lot au format JSON Lines (un paquet par ligne)."""
    return ("\n".join(json.dumps(p, separators=(",", ":")) for p in packets) + "\n").encode()


class LakeSink:
    """Écrit chaque lot comme un fichier JSON Lines dans bronze/ (local ou R2)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # Un seul client boto3 partagé : il est thread-safe et coûteux à créer.
        self._client = lake.make_r2_client(settings) if settings.lake_mode == "r2" else None

    def write_batch(self, packets: Sequence[Packet]) -> str:
        """Écrit le lot dans bronze/ et renvoie la clé du fichier."""
        key = bronze_key(packets)
        lake.write_bytes(self._settings, key, to_json_lines(packets), self._client)
        logger.debug("Lot écrit : %s (%d paquets)", key, len(packets))
        return key


class LocalSink(LakeSink):
    """Sink vers le dossier local du lake (développement et tests)."""

    def __init__(self, settings: Settings) -> None:
        if settings.lake_mode != "local":
            raise ValueError("LocalSink exige LAKE_MODE=local")
        super().__init__(settings)


class R2Sink(LakeSink):
    """Sink vers le bucket R2."""

    def __init__(self, settings: Settings) -> None:
        if settings.lake_mode != "r2":
            raise ValueError("R2Sink exige LAKE_MODE=r2")
        super().__init__(settings)


def make_sink(settings: Settings) -> Sink:
    """Sink adapté au mode du lake."""
    return R2Sink(settings) if settings.lake_mode == "r2" else LocalSink(settings)
