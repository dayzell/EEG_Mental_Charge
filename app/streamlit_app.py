"""Frontend Streamlit : détecteur de surcharge mentale en direct, sur un sujet de démo.

Lancement local : ``streamlit run app/streamlit_app.py``. La séance est analysée par
``eeg_pipeline.live`` (même moteur qu'en direct), puis rejouée dans le navigateur par le
lecteur de ``player.html`` : Streamlit ne redessine rien pendant la lecture, donc rien
ne clignote.
"""

from __future__ import annotations

import streamlit as st
from player import PLAYER_HEIGHT, build_payload, render_player

from eeg_pipeline import config, dataset, train
from eeg_pipeline.live import replay_session
from eeg_pipeline.simulator import split_packets

# Sujet de démo dont l'alerte se déclenche nettement pendant le test (AUC démo = 1,00).
DEFAULT_SUBJECT = "sub27"

st.set_page_config(page_title="Détecteur de surcharge mentale", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Chargement du modèle depuis le data lake…")
def load_model() -> tuple[object, dict]:
    """Modèle v1 et ses métadonnées, chargés une seule fois pour toute l'application."""
    return train.load_model(config.load_settings())


@st.cache_data(show_spinner="Analyse de la séance par le détecteur en direct…")
def session_player(subject: str) -> str:
    """Rejoue la séance d'un sujet paquet par paquet et renvoie le lecteur HTML."""
    model, metadata = load_model()
    settings = config.load_settings()
    packets = [
        (condition, seq, packet)
        for condition in config.CONDITIONS
        for seq, packet in enumerate(
            split_packets(dataset.load_recording(subject, condition, settings).to_numpy())
        )
    ]
    updates = replay_session(model, metadata["features"], packets)
    return render_player(build_payload(updates, subject, metadata))


def sidebar() -> str:
    """Choix du sujet ; les commandes de lecture sont dans le lecteur lui-même."""
    st.sidebar.title("🧠 Détecteur de charge")
    subject = st.sidebar.selectbox(
        "Sujet (jamais vu à l'entraînement)",
        config.DEMO_SUBJECTS,
        index=config.DEMO_SUBJECTS.index(DEFAULT_SUBJECT),
    )
    st.sidebar.caption(
        "Le casque rejoue 2 min 30 de repos puis 2 min 30 de test multitâche. "
        "Le modèle ne connaît pas ce sujet."
    )
    return subject


def about(metadata: dict) -> None:
    """Explications et scores du modèle, pour la démo."""
    lightgbm = next(s for s in metadata["cv_scores"] if s["model"] == metadata["model"])
    with st.expander("ℹ️ Comment ça marche"):
        st.markdown(
            f"""
- Toutes les **secondes**, un paquet de 128 échantillons × 14 canaux arrive du casque Emotiv.
- Toutes les **4 secondes**, la fenêtre est filtrée (1–40 Hz, coupe-bande 50 Hz) puis résumée
  en **{len(metadata["features"])} features** (puissance de chaque canal dans 5 bandes).
- Le modèle **{metadata["model"]}** (version {metadata["version"]}) donne la probabilité
  « multitâche » : c'est l'**indice de charge** entre 0 et 1.
- **Alerte** si la charge lissée reste au-dessus de {config.ALERT_ON_THRESHOLD} pendant
  {config.ALERT_ON_HOLD_SEC} s ; fin de l'alerte sous {config.ALERT_OFF_THRESHOLD}.
- Scores : AUC **{lightgbm["auc_mean"]:.2f}** en validation croisée par sujet,
  **{metadata["demo_scores"]["auc"]:.2f}** sur les sujets de démo.
- Le détecteur ne voit que le passé (filtre causal sur les 16 dernières secondes) : chaque
  fenêtre est calculée avec {config.LIVE_MARGIN_SEC} s de retard pour limiter les effets de bord.
  La séance est analysée paquet par paquet au chargement, puis rejouée par le navigateur.
"""
        )


def main() -> None:
    """Point d'entrée de la page."""
    st.title("Détecteur de surcharge mentale en temps réel")
    st.caption("EEG Emotiv EPOC · dataset STEW · pipeline R2 → Spark → LightGBM")
    try:
        _, metadata = load_model()
    except Exception as error:  # noqa: BLE001 — message clair plutôt qu'une trace brute
        st.error(
            "Impossible de charger le modèle depuis le data lake. Vérifie les secrets "
            f"`LAKE_MODE` et `R2_*`. Détail : {type(error).__name__}: {error}"
        )
        st.stop()
    subject = sidebar()
    # Le HTML vient de notre propre gabarit et de nos calculs, jamais d'une saisie utilisateur.
    st.iframe(session_player(subject), height=PLAYER_HEIGHT)
    about(metadata)


main()
