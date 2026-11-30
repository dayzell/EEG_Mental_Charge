"""Transformations Spark du data lake : bronze → silver → gold.

À exécuter uniquement sur Colab. La logique signal (filtres, features) vit dans
``features.py`` et est appliquée par groupe via ``applyInPandas``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pyspark
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from eeg_pipeline import dataset, lake
from eeg_pipeline.config import (
    BRONZE_PREFIX,
    CHANNELS,
    CONDITIONS,
    FS,
    GOLD_PREFIX,
    SAMPLES_PER_PACKET,
    SAMPLES_PER_WINDOW,
    SILVER_PREFIX,
    Settings,
)
from eeg_pipeline.features import feature_names, preprocess_signal, window_features

logger = logging.getLogger(__name__)

SESSION_KEYS: tuple[str, ...] = ("subject_id", "condition")
PACKET_KEYS: tuple[str, ...] = (*SESSION_KEYS, "seq")
WINDOW_KEYS: tuple[str, ...] = (*SESSION_KEYS, "window_id")

# Schéma du contrat de données (section 8 du cahier des charges).
BRONZE_SCHEMA = T.StructType(
    [
        T.StructField("subject_id", T.StringType()),
        T.StructField("condition", T.StringType()),
        T.StructField("seq", T.IntegerType()),
        T.StructField("event_time", T.StringType()),
        T.StructField("emitted_at", T.StringType()),
        T.StructField("fs", T.IntegerType()),
        T.StructField("channels", T.ArrayType(T.StringType())),
        T.StructField("samples", T.ArrayType(T.ArrayType(T.DoubleType()))),
    ]
)

SILVER_SCHEMA = T.StructType(
    [
        T.StructField("subject_id", T.StringType()),
        T.StructField("condition", T.StringType()),
        T.StructField("seq", T.IntegerType()),
        T.StructField("sample_idx", T.LongType()),
        T.StructField("sample_time", T.TimestampType()),
        *[T.StructField(channel, T.DoubleType()) for channel in CHANNELS],
    ]
)

WINDOW_SCHEMA = T.StructType(
    [
        T.StructField("subject_id", T.StringType()),
        T.StructField("condition", T.StringType()),
        T.StructField("window_id", T.LongType()),
        T.StructField("window_start", T.TimestampType()),
        *[T.StructField(name, T.DoubleType()) for name in feature_names()],
        T.StructField("artifact_flag", T.BooleanType()),
    ]
)

GOLD_SCHEMA = T.StructType(
    [
        *WINDOW_SCHEMA.fields,
        T.StructField("label", T.IntegerType()),
        T.StructField("rating", T.IntegerType()),
    ]
)

RATINGS_SCHEMA = T.StructType(
    [
        T.StructField("subject_id", T.StringType()),
        T.StructField("rating_rest", T.IntegerType()),
        T.StructField("rating_test", T.IntegerType()),
    ]
)


# --- Session Spark ---


def detect_hadoop_version() -> str:
    """Version de Hadoop embarquée par PySpark, lue sur le jar hadoop-client fourni."""
    jars_dir = Path(pyspark.__file__).parent / "jars"
    for jar in sorted(jars_dir.glob("hadoop-client-api-*.jar")):
        match = re.search(r"hadoop-client-api-(\d+\.\d+\.\d+)\.jar", jar.name)
        if match:
            return match.group(1)
    raise RuntimeError(f"Aucun jar hadoop-client-api trouvé dans {jars_dir}")


def build_spark(settings: Settings, app_name: str = "eeg-etl") -> SparkSession:
    """Crée la session Spark, configurée pour lire et écrire sur R2 si besoin."""
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        # Relancer un job ne remplace que les partitions qu'il réécrit : pas de doublons.
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
    )
    if settings.lake_mode == "r2":
        hadoop_version = detect_hadoop_version()
        logger.info("Hadoop embarqué : %s → hadoop-aws:%s", hadoop_version, hadoop_version)
        builder = (
            builder.config("spark.jars.packages", f"org.apache.hadoop:hadoop-aws:{hadoop_version}")
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
            .config("spark.hadoop.fs.s3a.endpoint", settings.r2_endpoint_url)
            .config("spark.hadoop.fs.s3a.endpoint.region", "auto")
            .config("spark.hadoop.fs.s3a.access.key", settings.r2_access_key_id)
            .config("spark.hadoop.fs.s3a.secret.key", settings.r2_secret_access_key)
            # R2 ne gère pas les URL de type « bucket.endpoint » : accès par chemin.
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
            )
        )
    return builder.getOrCreate()


# --- Bronze → silver ---


def read_bronze(spark: SparkSession, settings: Settings) -> DataFrame:
    """Lit tous les paquets JSON Lines de bronze avec le schéma du contrat."""
    return (
        spark.read.schema(BRONZE_SCHEMA)
        # Les dossiers date=/subject_id= ne doivent pas devenir des colonnes : subject_id
        # est déjà dans chaque paquet.
        .option("recursiveFileLookup", "true")
        .option("mode", "PERMISSIVE")
        .json(lake.lake_uri(settings, BRONZE_PREFIX))
    )


def _is_valid_packet() -> Column:
    """Condition de validité d'un paquet : clés présentes et dimensions attendues."""
    return (
        F.col("subject_id").isNotNull()
        & F.col("condition").isin(*CONDITIONS)
        & (F.col("seq") >= 0)
        & (F.col("fs") == FS)
        & (F.size("samples") == SAMPLES_PER_PACKET)
        & F.forall("samples", lambda row: F.size(row) == len(CHANNELS))
    )


def explode_packets(packets: DataFrame) -> DataFrame:
    """Une ligne par échantillon, avec ``sample_idx = seq × 128 + position``."""
    exploded = packets.select(
        *SESSION_KEYS,
        "seq",
        F.to_timestamp("event_time").alias("event_time"),
        F.posexplode("samples").alias("position", "values"),
    )
    return exploded.select(
        *SESSION_KEYS,
        "seq",
        (F.col("seq").cast("long") * SAMPLES_PER_PACKET + F.col("position")).alias("sample_idx"),
        (F.col("event_time").cast("double") + F.col("position") / FS)
        .cast("timestamp")
        .alias("sample_time"),
        *[F.col("values")[i].alias(channel) for i, channel in enumerate(CHANNELS)],
    )


def _clean_session(session: pd.DataFrame) -> pd.DataFrame:
    """Filtre le signal d'une session complète (un groupe sujet × condition)."""
    session = session.sort_values("sample_idx").reset_index(drop=True)
    channels = list(CHANNELS)
    session[channels] = preprocess_signal(session[channels].to_numpy(), FS)
    return session


def clean_bronze(packets: DataFrame) -> DataFrame:
    """Bronze → silver : filtrage, dédoublonnage, explosion puis filtres par session."""
    samples = explode_packets(packets.filter(_is_valid_packet()).dropDuplicates(PACKET_KEYS))
    return samples.groupBy(*SESSION_KEYS).applyInPandas(_clean_session, SILVER_SCHEMA)


def bronze_to_silver(
    spark: SparkSession, settings: Settings, subjects: Sequence[str] | None = None
) -> None:
    """Job bronze → silver, écrit en Parquet partitionné par sujet."""
    packets = read_bronze(spark, settings)
    if subjects:
        packets = packets.filter(F.col("subject_id").isin(*subjects))
    (
        clean_bronze(packets)
        .write.mode("overwrite")
        .partitionBy("subject_id")
        .parquet(lake.lake_uri(settings, SILVER_PREFIX))
    )


# --- Silver → gold ---


def read_silver(spark: SparkSession, settings: Settings) -> DataFrame:
    """Lit les échantillons propres de silver."""
    return spark.read.schema(SILVER_SCHEMA).parquet(lake.lake_uri(settings, SILVER_PREFIX))


def _window_to_features(window: pd.DataFrame) -> pd.DataFrame:
    """Features d'une fenêtre ; renvoie une table vide si la fenêtre est incomplète."""
    if len(window) != SAMPLES_PER_WINDOW:
        return pd.DataFrame(columns=WINDOW_SCHEMA.fieldNames())
    window = window.sort_values("sample_idx")
    features = window_features(window[list(CHANNELS)].to_numpy(), FS)
    first = window.iloc[0]
    row = {
        "subject_id": first["subject_id"],
        "condition": first["condition"],
        "window_id": int(first["window_id"]),
        "window_start": first["sample_time"],
        **features,
    }
    return pd.DataFrame([row], columns=WINDOW_SCHEMA.fieldNames())


def ratings_frame(spark: SparkSession, settings: Settings) -> DataFrame:
    """Notes STEW sous forme de DataFrame Spark ; notes absentes = null."""
    ratings = dataset.load_ratings(settings)
    # Conversion explicite <NA> → None : Spark ne connaît pas les entiers nullables pandas.
    rows = [
        (
            row.subject_id,
            None if pd.isna(row.rating_rest) else int(row.rating_rest),
            None if pd.isna(row.rating_test) else int(row.rating_test),
        )
        for row in ratings.itertuples(index=False)
    ]
    return spark.createDataFrame(rows, RATINGS_SCHEMA)


def add_labels(windows: DataFrame, ratings: DataFrame) -> DataFrame:
    """Ajoute ``label`` (1 = multitâche) et ``rating`` (note de la session, null si absente)."""
    rated = windows.join(F.broadcast(ratings), on="subject_id", how="left")
    return (
        rated.withColumn("label", (F.col("condition") == "hi").cast("int"))
        .withColumn(
            "rating",
            F.when(F.col("condition") == "lo", F.col("rating_rest")).otherwise(
                F.col("rating_test")
            ),
        )
        .drop("rating_rest", "rating_test")
    )


def compute_windows(samples: DataFrame) -> DataFrame:
    """Silver → fenêtres de 4 s sans chevauchement, une ligne de features par fenêtre."""
    with_window = samples.withColumn(
        "window_id", F.floor(F.col("sample_idx") / SAMPLES_PER_WINDOW).cast("long")
    )
    return with_window.groupBy(*WINDOW_KEYS).applyInPandas(_window_to_features, WINDOW_SCHEMA)


def silver_to_gold(
    spark: SparkSession, settings: Settings, subjects: Sequence[str] | None = None
) -> None:
    """Job silver → gold, écrit en Parquet partitionné par sujet."""
    samples = read_silver(spark, settings)
    if subjects:
        samples = samples.filter(F.col("subject_id").isin(*subjects))
    gold = add_labels(compute_windows(samples), ratings_frame(spark, settings))
    (
        gold.write.mode("overwrite")
        .partitionBy("subject_id")
        .parquet(lake.lake_uri(settings, GOLD_PREFIX))
    )


def read_gold(spark: SparkSession, settings: Settings) -> DataFrame:
    """Lit la table gold des fenêtres."""
    return spark.read.schema(GOLD_SCHEMA).parquet(lake.lake_uri(settings, GOLD_PREFIX))
