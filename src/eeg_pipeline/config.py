"""Constantes du projet et lecture de la configuration.

C'est le seul module autorisé à lire les secrets. Ordre de priorité des sources :
1. variables d'environnement du processus ;
2. secrets Colab (``google.colab.userdata``), uniquement sur Colab ;
3. fichier ``.env`` (développement local).

Rien n'est lu à l'import : il faut appeler ``load_settings()`` explicitement.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from getpass import getpass
from pathlib import Path
from types import ModuleType
from typing import Literal

from dotenv import dotenv_values, find_dotenv

logger = logging.getLogger(__name__)

# --- Signal EEG (casque Emotiv EPOC du dataset STEW) ---

FS = 128  # fréquence d'échantillonnage, en Hz
# Ordre des colonnes dans les fichiers STEW : il sert aussi d'ordre dans les paquets.
CHANNELS: tuple[str, ...] = (
    "AF3",
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
)
CONDITIONS: tuple[str, ...] = ("lo", "hi")  # lo = repos, hi = test multitâche SIMKAP
N_SUBJECTS = 48
RECORDING_SEC = 150  # durée de chaque enregistrement (2,5 min)

# --- Découpage temporel ---

PACKET_SEC = 1  # un paquet du simulateur = 1 s de signal
WINDOW_SEC = 4  # une fenêtre de features = 4 s, sans chevauchement
SAMPLES_PER_PACKET = FS * PACKET_SEC
SAMPLES_PER_WINDOW = FS * WINDOW_SEC
RECORDING_SAMPLES = FS * RECORDING_SEC

# --- Simulateur ---

DEFAULT_BATCH_SIZE = 5  # paquets par fichier JSON Lines écrit dans bronze
DEFAULT_SPEED = 1.0  # 1.0 = temps réel, 0 = aussi vite que possible

# --- Prétraitement du signal ---

BANDPASS_HZ: tuple[float, float] = (1.0, 40.0)
NOTCH_HZ = 50.0  # fréquence du secteur en Europe
NOTCH_QUALITY = 30.0
FILTER_ORDER = 4
# Au-delà de cette amplitude crête à crête (µV, signal filtré), la fenêtre est suspecte
# (clignement, mouvement, mauvais contact).
ARTIFACT_PTP_UV = 150.0

# --- Bandes de fréquences (Hz) : borne basse incluse, borne haute exclue ---

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}
WELCH_SEGMENT_SEC = 1  # segments de 1 s : résolution de 1 Hz, assez fine pour ces bandes
FRONTAL_CHANNELS: tuple[str, ...] = ("AF3", "AF4", "F3", "F4")
POSTERIOR_CHANNELS: tuple[str, ...] = ("P7", "P8", "O1", "O2")
LOG_EPSILON = 1e-12  # évite log(0) sur un canal plat

# --- Entraînement ---

RANDOM_SEED = 42
CV_FOLDS = 5
MODEL_VERSION = "v1"
LGBM_PARAMS: dict[str, int | float] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    # Arbres petits : peu de sujets, on limite le surapprentissage.
    "num_leaves": 15,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}
LOGREG_MAX_ITER = 2000

# --- Détection en direct (frontend) ---

# En direct on n'a que le passé : le filtre tourne sur un tampon glissant, et chaque
# fenêtre attend une marge après elle pour échapper aux effets de bord du filtre.
LIVE_CONTEXT_SEC = 16
LIVE_MARGIN_SEC = 2
SMOOTHING_SEC = 30  # lissage de l'indice de charge
ALERT_ON_THRESHOLD = 0.7
ALERT_ON_HOLD_SEC = 60  # la charge lissée doit rester au-dessus du seuil aussi longtemps
ALERT_OFF_THRESHOLD = 0.5  # hystérésis : seuil d'arrêt plus bas que le seuil de déclenchement
ACTIVITY_WINDOW_SEC = 2  # signal utilisé pour l'activité affichée sur chaque électrode
ACTIVITY_HISTORY_PACKETS = 60  # référence glissante pour normaliser cette activité
SIGNAL_DISPLAY_SEC = 5  # durée de la bande de signal qui défile à l'écran

# --- Répartition des sujets ---

# Réservés à la démo et à l'évaluation finale : JAMAIS utilisés pour l'entraînement.
# Tirage unique, figé ici pour qu'il ne change plus jamais :
#   sorted(np.random.default_rng(42).choice(np.arange(1, 49), size=10, replace=False))
# Le sujet 5 n'a pas de note : sans gêne, l'évaluation porte sur le label repos/test.
DEMO_SUBJECTS: tuple[str, ...] = (
    "sub04",
    "sub05",
    "sub10",
    "sub19",
    "sub27",
    "sub31",
    "sub33",
    "sub38",
    "sub43",
    "sub45",
)

# --- Organisation du data lake (mêmes préfixes en local et sur R2) ---

RAW_PREFIX = "raw/stew"
BRONZE_PREFIX = "bronze"
SILVER_PREFIX = "silver/eeg_samples"
GOLD_PREFIX = "gold/window_features"
MODELS_PREFIX = "models"
RECORDING_FILE_TEMPLATE = "{subject_id}_{condition}.txt"
RATINGS_FILE = "ratings.txt"
R2_REGION = "auto"  # R2 n'a pas de régions AWS : « auto » est la valeur attendue

# --- Paramètres d'exécution (lus par load_settings) ---

LakeMode = Literal["local", "r2"]
LAKE_MODES: tuple[str, ...] = ("local", "r2")
DEFAULT_LOCAL_LAKE_DIR = "lake"
R2_KEYS: tuple[str, ...] = (
    "R2_ENDPOINT_URL",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_BUCKET",
)
SETTINGS_KEYS: tuple[str, ...] = ("LAKE_MODE", "LOCAL_LAKE_DIR", *R2_KEYS)


# Passe à False dès qu'une lecture de secret Colab expire, pour toute la session.
_colab_secrets_reachable = True


@dataclass(frozen=True)
class Settings:
    """Paramètres d'exécution : où se trouve le data lake et comment s'y connecter."""

    lake_mode: LakeMode
    local_lake_dir: Path
    # repr=False : identifiants et URL de connexion ne doivent jamais s'afficher dans un log
    # ou dans la sortie d'un notebook (qui finit souvent sur GitHub).
    r2_endpoint_url: str | None = field(default=None, repr=False)
    r2_access_key_id: str | None = field(default=None, repr=False)
    r2_secret_access_key: str | None = field(default=None, repr=False)
    r2_bucket: str | None = None


def load_settings(env_file: Path | None = None) -> Settings:
    """Lit la configuration depuis l'environnement, les secrets Colab puis le fichier .env."""
    values = _read_values(env_file)
    lake_mode = _resolve_lake_mode(values.get("LAKE_MODE"))
    if lake_mode == "r2":
        missing = [key for key in R2_KEYS if key not in values]
        # Sur Colab piloté depuis VS Code, les secrets sont inaccessibles : on les demande
        # plutôt que d'échouer, quelle que soit la version de la cellule qui appelle.
        if missing and _colab_userdata() is not None:
            prompt_missing_secrets()
            values = _read_values(env_file)
            missing = [key for key in R2_KEYS if key not in values]
        if missing:
            raise ValueError(f"LAKE_MODE=r2 mais variables manquantes : {', '.join(missing)}")
    return Settings(
        lake_mode=lake_mode,
        local_lake_dir=Path(values.get("LOCAL_LAKE_DIR", DEFAULT_LOCAL_LAKE_DIR)),
        r2_endpoint_url=values.get("R2_ENDPOINT_URL"),
        r2_access_key_id=values.get("R2_ACCESS_KEY_ID"),
        r2_secret_access_key=values.get("R2_SECRET_ACCESS_KEY"),
        r2_bucket=values.get("R2_BUCKET"),
    )


def prompt_missing_secrets() -> None:
    """Demande les variables R2 introuvables et les place dans l'environnement du processus."""
    values = _read_values(None)
    os.environ["LAKE_MODE"] = values.get("LAKE_MODE", "r2")
    for key in R2_KEYS:
        if key not in values:
            # getpass : la valeur saisie ne s'affiche pas et n'est pas gardée dans le notebook.
            os.environ[key] = getpass(f"{key} : ").strip()


def _resolve_lake_mode(raw_mode: str | None) -> LakeMode:
    """Valide LAKE_MODE ; par défaut r2 sur Colab, local ailleurs."""
    # Sur Colab, le disque du runtime est effacé à la déconnexion : R2 par défaut évite
    # d'y laisser des données par oubli.
    default_mode = "r2" if _colab_userdata() is not None else "local"
    mode = (raw_mode or default_mode).strip().lower()
    if mode not in LAKE_MODES:
        raise ValueError(f"LAKE_MODE invalide : {raw_mode!r} (attendu : {', '.join(LAKE_MODES)})")
    return mode  # type: ignore[return-value]


def _read_values(env_file: Path | None) -> dict[str, str]:
    """Fusionne les sources de configuration en respectant leur priorité."""
    dotenv_path = env_file or find_dotenv(usecwd=True)
    # dotenv_values ne modifie pas os.environ, contrairement à load_dotenv.
    file_values = dotenv_values(dotenv_path) if dotenv_path else {}
    values: dict[str, str] = {}
    for key in SETTINGS_KEYS:
        value = os.environ.get(key) or _read_colab_secret(key) or file_values.get(key)
        # Une variable vide (ex. copiée telle quelle de .env.example) compte comme absente.
        if value:
            values[key] = value
    return values


def _read_colab_secret(key: str) -> str | None:
    """Lit un secret Colab, ou renvoie None hors Colab ou si le secret est inaccessible."""
    global _colab_secrets_reachable
    userdata = _colab_userdata()
    if userdata is None or not _colab_secrets_reachable:
        return None
    try:
        return userdata.get(key)
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        return None
    except userdata.TimeoutException:
        # Runtime piloté hors de l'interface Colab (ex. extension VS Code) : les secrets
        # n'y sont pas servis. On n'insiste pas, chaque tentative coûte un long délai.
        _colab_secrets_reachable = False
        logger.warning("Secrets Colab inaccessibles : utiliser config.prompt_missing_secrets()")
        return None


def _colab_userdata() -> ModuleType | None:
    """Renvoie le module des secrets Colab, ou None si on n'est pas sur Colab."""
    try:
        from google.colab import userdata
    except ImportError:
        return None
    return userdata
