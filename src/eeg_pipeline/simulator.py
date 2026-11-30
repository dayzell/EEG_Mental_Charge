"""Simulateur d'ingestion : rejoue les enregistrements STEW comme des casques en direct.

Chaque sujet est un casque (un thread) qui émet un paquet par seconde de signal :
d'abord la session de repos (``lo``), puis la session multitâche (``hi``).
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from eeg_pipeline.config import (
    CHANNELS,
    CONDITIONS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SPEED,
    FS,
    PACKET_SEC,
    SAMPLES_PER_PACKET,
)
from eeg_pipeline.sinks import Packet, Sink

logger = logging.getLogger(__name__)

RecordingLoader = Callable[[str, str], pd.DataFrame]


@dataclass(frozen=True)
class SubjectReport:
    """Bilan de la simulation d'un casque."""

    subject_id: str
    packets: int  # paquets émis, doublons compris
    duplicates: int
    files: int


def format_timestamp(moment: datetime) -> str:
    """Horodatage ISO 8601 en UTC à la milliseconde, suffixe « Z » (contrat de données)."""
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_packet(
    subject: str, condition: str, seq: int, samples: np.ndarray, session_start: datetime
) -> Packet:
    """Construit un paquet conforme au contrat de données (``emitted_at`` posé à l'envoi)."""
    return {
        "subject_id": subject,
        "condition": condition,
        "seq": seq,
        "event_time": format_timestamp(session_start + timedelta(seconds=seq * PACKET_SEC)),
        "emitted_at": None,
        "fs": FS,
        "channels": list(CHANNELS),
        "samples": samples.tolist(),
    }


def split_packets(signal: np.ndarray) -> list[np.ndarray]:
    """Découpe un signal (échantillons × canaux) en paquets complets d'une seconde."""
    n_packets, remainder = divmod(len(signal), SAMPLES_PER_PACKET)
    if remainder:
        logger.warning("Fin de signal incomplète ignorée (%d échantillons)", remainder)
    return [signal[i * SAMPLES_PER_PACKET : (i + 1) * SAMPLES_PER_PACKET] for i in range(n_packets)]


class _Pacer:
    """Cadence l'émission : le paquet n part à t0 + n × durée / speed, sans dérive."""

    def __init__(self, speed: float) -> None:
        self._interval = PACKET_SEC / speed if speed > 0 else 0.0
        self._start = time.monotonic()
        self._count = 0

    def wait_next(self) -> None:
        """Attend l'instant d'émission du prochain paquet."""
        if self._interval:
            delay = self._start + self._count * self._interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        self._count += 1


def simulate_subject(
    subject: str,
    loader: RecordingLoader,
    sink: Sink,
    start_time: datetime,
    speed: float = DEFAULT_SPEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    duplicate_rate: float = 0.0,
    seed: int | None = None,
) -> SubjectReport:
    """Rejoue les deux sessions d'un sujet et les envoie au sink par lots."""
    rng = random.Random(seed)
    pacer = _Pacer(speed)
    session_start = start_time
    packets = duplicates = files = 0
    for condition in CONDITIONS:
        signal = loader(subject, condition).loc[:, list(CHANNELS)].to_numpy()
        batch: list[Packet] = []
        chunks = split_packets(signal)
        for seq, chunk in enumerate(chunks):
            pacer.wait_next()
            packet = build_packet(subject, condition, seq, chunk, session_start)
            packet["emitted_at"] = format_timestamp(datetime.now(timezone.utc))
            batch.append(packet)
            # Renvoi volontaire d'un paquet déjà émis : simule un « at-least-once » réseau.
            if rng.random() < duplicate_rate:
                batch.append(dict(packet))
                duplicates += 1
            if len(batch) >= batch_size:
                packets, files = packets + len(batch), files + 1
                sink.write_batch(batch)
                batch = []
        if batch:
            packets, files = packets + len(batch), files + 1
            sink.write_batch(batch)
        # La session multitâche commence quand la session de repos se termine.
        session_start += timedelta(seconds=len(chunks) * PACKET_SEC)
    logger.info("%s : %d paquets (%d doublons), %d fichiers", subject, packets, duplicates, files)
    return SubjectReport(subject, packets, duplicates, files)


def run_simulation(
    subjects: Sequence[str],
    loader: RecordingLoader,
    sink: Sink,
    speed: float = DEFAULT_SPEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    duplicate_rate: float = 0.0,
    seed: int | None = None,
    start_time: datetime | None = None,
) -> list[SubjectReport]:
    """Rejoue plusieurs casques en parallèle (un thread par sujet)."""
    if batch_size < 1:
        raise ValueError("batch_size doit être >= 1")
    if not 0.0 <= duplicate_rate <= 1.0:
        raise ValueError("duplicate_rate doit être entre 0 et 1")
    start_time = start_time or datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=max(1, len(subjects))) as pool:
        futures = [
            pool.submit(
                simulate_subject,
                subject,
                loader,
                sink,
                start_time,
                speed,
                batch_size,
                duplicate_rate,
                None if seed is None else seed + index,
            )
            for index, subject in enumerate(subjects)
        ]
        return [future.result() for future in futures]
