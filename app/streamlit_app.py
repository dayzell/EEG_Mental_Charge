"""Frontend Streamlit : détecteur de surcharge mentale en direct, sur un sujet de démo.

Lancement local : ``streamlit run app/streamlit_app.py``. La séance est analysée par
``eeg_pipeline.live`` (même moteur qu'en direct), puis rejouée dans le navigateur par le
lecteur de ``player.html`` : Streamlit ne redessine rien pendant la lecture, donc rien
ne clignote.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from player import build_payload, render_player

from eeg_pipeline import config, dataset, train
from eeg_pipeline.live import replay_session
from eeg_pipeline.simulator import split_packets

# Sujet de démo dont l'alerte se déclenche nettement pendant le test (AUC démo = 1,00).
DEFAULT_SUBJECT = "sub27"

# Le lecteur porte son propre en-tête (logo pensor) : on masque l'habillage Streamlit
# (barre du haut, menu, décoration) et on resserre les marges de la page.
CHROME_CSS = """
<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], footer { display: none !important; }
[data-testid="stMainBlockContainer"], .block-container {
  padding-top: 0.75rem !important; padding-bottom: 1rem !important; max-width: 1440px;
}
</style>
"""

st.set_page_config(
    page_title="pensor · Surcharge mentale",
    # Symbole pensor dans l'onglet du navigateur.
    page_icon=str(Path(__file__).with_name("assets") / "pensor_icon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)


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


def selected_subject() -> str:
    """Sujet choisi dans le lecteur (transmis par l'URL ?subject=…), sinon celui par défaut."""
    requested = st.query_params.get("subject", DEFAULT_SUBJECT)
    # Valeur venue de l'URL : on n'accepte qu'un sujet de démo connu.
    return requested if requested in config.DEMO_SUBJECTS else DEFAULT_SUBJECT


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
    st.markdown(CHROME_CSS, unsafe_allow_html=True)
    try:
        _, metadata = load_model()
    except Exception as error:  # noqa: BLE001 — message clair plutôt qu'une trace brute
        st.error(
            "Impossible de charger le modèle depuis le data lake. Vérifie les secrets "
            f"`LAKE_MODE` et `R2_*`. Détail : {type(error).__name__}: {error}"
        )
        st.stop()
    subject = selected_subject()
    # Le HTML vient de notre propre gabarit et de nos calculs, jamais d'une saisie utilisateur.
    # height="content" : l'iframe prend la hauteur exacte du lecteur, sans barre de défilement.
    st.iframe(session_player(subject), height="content")
    about(metadata)


main()
