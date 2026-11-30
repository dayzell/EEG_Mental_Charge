"""Accès au data lake : même interface pour le dossier local et le bucket R2.

Les clés sont des chemins relatifs à la racine du lake (ex. ``raw/stew/sub01_hi.txt``),
identiques dans les deux modes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import boto3

from eeg_pipeline.config import R2_REGION, Settings


def make_r2_client(settings: Settings) -> Any:
    """Crée un client S3 (boto3) pointé sur le bucket R2."""
    return boto3.client(
        "s3",
        endpoint_url=settings.r2_endpoint_url,
        aws_access_key_id=settings.r2_access_key_id,
        aws_secret_access_key=settings.r2_secret_access_key,
        region_name=R2_REGION,
    )


def local_path(settings: Settings, key: str) -> Path:
    """Chemin sur le disque d'une clé du lake (mode local)."""
    return settings.local_lake_dir / key


def lake_uri(settings: Settings, key: str) -> str:
    """URI d'une clé lisible par Spark : chemin absolu en local, ``s3a://`` sur R2."""
    if settings.lake_mode == "r2":
        return f"s3a://{settings.r2_bucket}/{key.strip('/')}"
    return local_path(settings, key).resolve().as_posix()


def read_bytes(settings: Settings, key: str, client: Any | None = None) -> bytes:
    """Lit le contenu brut d'un objet du lake."""
    if settings.lake_mode == "local":
        return local_path(settings, key).read_bytes()
    client = client or make_r2_client(settings)
    return client.get_object(Bucket=settings.r2_bucket, Key=key)["Body"].read()


def write_bytes(settings: Settings, key: str, data: bytes, client: Any | None = None) -> None:
    """Écrit (ou écrase) un objet du lake."""
    if settings.lake_mode == "local":
        path = local_path(settings, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return
    client = client or make_r2_client(settings)
    client.put_object(Bucket=settings.r2_bucket, Key=key, Body=data)


def list_keys(settings: Settings, prefix: str, client: Any | None = None) -> list[str]:
    """Liste triée des clés du lake qui commencent par ``prefix``."""
    if settings.lake_mode == "local":
        root = settings.local_lake_dir
        base = local_path(settings, prefix)
        if not base.exists():
            return []
        return sorted(p.relative_to(root).as_posix() for p in base.rglob("*") if p.is_file())
    client = client or make_r2_client(settings)
    paginator = client.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=settings.r2_bucket, Prefix=prefix):
        keys.extend(obj["Key"] for obj in page.get("Contents", []))
    return sorted(keys)


def upload_files(settings: Settings, files: dict[str, Path], prefix: str) -> list[str]:
    """Copie des fichiers locaux sous ``prefix`` (nom cible -> chemin source) ; renvoie les clés."""
    client = make_r2_client(settings) if settings.lake_mode == "r2" else None
    keys = []
    for name, path in sorted(files.items()):
        key = f"{prefix.rstrip('/')}/{name}"
        write_bytes(settings, key, path.read_bytes(), client)
        keys.append(key)
    return keys
