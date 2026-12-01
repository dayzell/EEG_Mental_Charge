"""Frontend Streamlit : détecteur de surcharge mentale en direct, sur un sujet de démo.

Lancement local : ``streamlit run app/streamlit_app.py``. Toute la logique de calcul vit dans
``eeg_pipeline.live`` ; cette page ne fait que rejouer les paquets et afficher les résultats.
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st
from charts import brain_figure, gauge_figure, load_steps, signal_figure, timeline_figure

from eeg_pipeline import config, dataset, train
from eeg_pipeline.live import LiveDetector, LiveUpdate
from eeg_pipeline.simulator import split_packets

TICK_SEC = 0.5  # fréquence de rafraîchissement de l'écran
MAX_PACKETS_PER_TICK = 40  # au-delà, on saute en avant plutôt que de figer l'interface
SPEEDS = {"×1 (temps réel)": 1, "×5": 5, "×10": 10, "×20": 20}
BRAIN_BANDS = {
    "Toutes bandes (1–40 Hz)": "all",
    "Theta (4–8 Hz)": "theta",
    "Alpha (8–13 Hz)": "alpha",
    "Beta (13–30 Hz)": "beta",
}
# Plages des jauges : percentiles 2–98 % observés sur les 48 sujets de STEW.
THETA_ALPHA_RANGE = (-2.0, 7.0)
ENGAGEMENT_RANGE = (0.0, 1.0)
PHASE_LABELS = {"lo": "😌 Repos", "hi": "🧩 Test multitâche (SIMKAP)"}
TOTAL_SEC = config.RECORDING_SEC * len(config.CONDITIONS)
# Sujet de démo dont l'alerte se déclenche nettement pendant le test (AUC démo = 1,00).
DEFAULT_SUBJECT = "sub27"

st.set_page_config(page_title="Détecteur de surcharge mentale", page_icon="🧠", layout="wide")

# Streamlit grise les éléments pendant chaque rafraîchissement (data-stale) : à 2 Hz,
# cela fait clignoter toute la page. On garde l'image précédente pleinement visible.
NO_FLICKER_CSS = """
<style>
[data-stale="true"] { opacity: 1 !important; transition: none !important; }
[data-testid="stStatusWidget"] { visibility: hidden; }
</style>
"""


@st.cache_resource(show_spinner="Chargement du modèle depuis le data lake…")
def load_model() -> tuple[object, dict]:
    """Modèle v1 et ses métadonnées, chargés une seule fois pour toute l'application."""
    return train.load_model(config.load_settings())


@st.cache_data(show_spinner="Chargement de l'enregistrement EEG…")
def load_packets(subject: str) -> list[tuple[str, int, np.ndarray]]:
    """Paquets d'une seconde d'un sujet : repos puis test, comme le simulateur."""
    settings = config.load_settings()
    packets = []
    for condition in config.CONDITIONS:
        signal = dataset.load_recording(subject, condition, settings).to_numpy()
        packets += [(condition, seq, p) for seq, p in enumerate(split_packets(signal))]
    return packets


def reset(subject: str) -> None:
    """Repart du début de la séance pour ``subject``."""
    model, metadata = load_model()
    st.session_state.update(
        subject=subject,
        detector=LiveDetector(model, metadata["features"]),
        cursor=0,
        predictions=[],
        last=None,
        running=False,
    )


def rebase_clock() -> None:
    """Recale l'horloge du rejeu (démarrage, reprise ou changement de vitesse)."""
    st.session_state.anchor_time = time.monotonic()
    st.session_state.anchor_cursor = st.session_state.cursor


def advance(packets: list[tuple[str, int, np.ndarray]], speed: int) -> None:
    """Envoie au détecteur les paquets « arrivés » depuis le dernier rafraîchissement."""
    state = st.session_state
    elapsed = time.monotonic() - state.anchor_time
    due = min(state.anchor_cursor + int(elapsed * speed), len(packets))
    if due - state.cursor > MAX_PACKETS_PER_TICK:
        due = state.cursor + MAX_PACKETS_PER_TICK
        rebase_clock()
    for condition, seq, samples in packets[state.cursor : due]:
        update: LiveUpdate = state.detector.push(condition, seq, samples)
        state.last = update
        if update.prediction:
            state.predictions.append(update.prediction)
    state.cursor = due
    if state.cursor >= len(packets):
        state.running = False


def status_banner() -> None:
    """Bandeau d'état : normal, charge élevée ou alerte de surcharge."""
    predictions = st.session_state.predictions
    if not predictions:
        color, text = "#3a3f5c", "⏳ En attente des premières fenêtres de 4 s…"
    elif predictions[-1].alert:
        color, text = "#e74c3c", "🚨 ALERTE SURCHARGE — charge élevée maintenue depuis plus de 60 s"
    elif predictions[-1].smoothed >= config.ALERT_OFF_THRESHOLD:
        color, text = "#f39c12", "⚠️ Charge élevée — à surveiller"
    else:
        color, text = "#2ecc71", "✅ Charge normale"
    st.markdown(
        f"<div style='background:{color};padding:14px 20px;border-radius:12px;"
        f"font-size:1.25rem;font-weight:600;color:white'>{text}</div>",
        unsafe_allow_html=True,
    )


def render_dashboard(packets: list[tuple[str, int, np.ndarray]], speed: int, band: str) -> None:
    """Corps de la page : rafraîchi seul, sans recharger la barre latérale."""
    state = st.session_state
    if state.running:
        advance(packets, speed)
        if not state.running:
            st.rerun()  # séance terminée : on coupe le minuteur de rafraîchissement
    last: LiveUpdate | None = state.last
    prediction = state.predictions[-1] if state.predictions else None

    status_banner()
    elapsed = last.time_sec if last else 0
    cols = st.columns(4)
    cols[0].metric("Temps de séance", f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}")
    cols[1].metric("Phase", PHASE_LABELS[last.condition] if last else "—")
    cols[2].metric("Paquets reçus", f"{state.cursor} / {len(packets)}")
    cols[3].metric("Fenêtres analysées", len(state.predictions))
    st.progress(state.cursor / len(packets))

    left, right = st.columns([1.15, 1])
    with left:
        activity = last.activity[band] if last else np.zeros(len(config.CHANNELS))
        st.plotly_chart(brain_figure(activity, "Activité cérébrale en direct"), key="brain")
    with right:
        g1, g2 = st.columns(2)
        load = prediction.load if prediction else None
        smoothed = prediction.smoothed if prediction else None
        g1.plotly_chart(
            gauge_figure(load, "Charge instantanée", (0, 1), load_steps()), key="g_load"
        )
        g2.plotly_chart(
            gauge_figure(smoothed, "Charge lissée (30 s)", (0, 1), load_steps()), key="g_smooth"
        )
        g3, g4 = st.columns(2)
        g3.plotly_chart(
            gauge_figure(
                prediction.theta_alpha_ratio if prediction else None,
                "Theta frontal / alpha postérieur",
                THETA_ALPHA_RANGE,
            ),
            key="g_theta",
        )
        g4.plotly_chart(
            gauge_figure(
                prediction.engagement_index if prediction else None,
                "Indice d'engagement β/(α+θ)",
                ENGAGEMENT_RANGE,
            ),
            key="g_engagement",
        )

    if last is not None:
        st.plotly_chart(signal_figure(last.signal, last.time_sec), key="signal")
    st.plotly_chart(timeline_figure(state.predictions, TOTAL_SEC), key="timeline")


def sidebar() -> tuple[str, int, str]:
    """Commandes : sujet, vitesse, bande affichée, lecture/pause/remise à zéro."""
    st.sidebar.title("🧠 Détecteur de charge")
    subject = st.sidebar.selectbox(
        "Sujet (jamais vu à l'entraînement)",
        config.DEMO_SUBJECTS,
        index=config.DEMO_SUBJECTS.index(DEFAULT_SUBJECT),
        key="subject_choice",
    )
    if st.session_state.get("subject") != subject:
        reset(subject)
    speed = SPEEDS[st.sidebar.radio("Vitesse de rejeu", list(SPEEDS), index=1)]
    if st.session_state.get("speed") != speed:
        st.session_state.speed = speed
        rebase_clock()
    band = BRAIN_BANDS[st.sidebar.selectbox("Bande affichée sur le cerveau", list(BRAIN_BANDS))]

    play, pause, restart = st.sidebar.columns(3)
    if play.button("▶", help="Démarrer / reprendre", width="stretch"):
        st.session_state.running = True
        rebase_clock()
    if pause.button("⏸", help="Pause", width="stretch"):
        st.session_state.running = False
    if restart.button("⟲", help="Recommencer la séance", width="stretch"):
        reset(subject)
    st.sidebar.caption(
        "Le casque rejoue 2 min 30 de repos puis 2 min 30 de test multitâche. "
        "Le modèle ne connaît pas ce sujet."
    )
    return subject, speed, band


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
- En direct, le filtre ne voit que le passé : chaque fenêtre est calculée avec
  {config.LIVE_MARGIN_SEC} s de retard pour limiter les effets de bord.
"""
        )


def main() -> None:
    """Point d'entrée de la page."""
    st.markdown(NO_FLICKER_CSS, unsafe_allow_html=True)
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
    subject, speed, band = sidebar()
    packets = load_packets(subject)
    run_every = TICK_SEC if st.session_state.running else None
    st.fragment(run_every=run_every)(render_dashboard)(packets, speed, band)
    about(metadata)


main()
