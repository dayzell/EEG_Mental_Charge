# CLAUDE.md — Détecteur de surcharge mentale en temps réel (EEG)
https://github.com/dayzell/EEG_Mental_Charge.git
Ce fichier décrit le projet (cahier des charges) puis les règles de travail. Claude Code doit le lire en entier avant toute tâche.
Tu as acces aux pluging cloudflare et Neon Postgrad
---

# PARTIE 1 — CAHIER DES CHARGES

## 1. Contexte

Projet étudiant réalisé pour le cours **« Data dans le Cloud »**. L'évaluation porte avant tout sur la **chaîne de données** : ingestion d'un flux simulé, stockage dans un data lake cloud, transformation avec Spark. Le machine learning est la dernière brique et reste volontairement simple.

Contraintes générales :
- tout s'exécute dans le cloud, avec des **services gratuits uniquement** ;
- langage : **Python** ;
- exécution sur **Google Colab** (offre gratuite, runtime CPU), utilisé **dans le navigateur** (colab.research.google.com), notebooks ouverts depuis GitHub.

## 2. Le besoin

Des personnes en situation de multitâche intense (opérateurs de salle de contrôle, pilotes, trader, militaires, étudiants en révision) saturent sans s'en rendre compte, ce qui fait chuter leur performance et augmente le risque d'erreur.

**Objectif du système** : mesurer en continu l'activité cérébrale (EEG) d'une personne équipée d'un casque, estimer son **niveau de charge mentale**, et la prévenir lorsqu'elle approche de la surcharge.

Comme nous n'avons pas de vrais casques, on **rejoue un dataset public** comme si les signaux arrivaient en direct.

## 3. Le dataset : STEW

**STEW (Simultaneous Task EEG Workload)**, IEEE DataPort, accès gratuit avec un compte IEEE. Téléchargé manuellement par l'utilisateur, puis déposé sur R2 sous `raw/stew/`.

- 48 sujets, casque grand public **Emotiv EPOC**, **14 canaux**, **128 Hz**.
- Deux enregistrements de **2,5 minutes** par sujet (soit 19 200 échantillons) :
  - `subXX_lo.txt` : sujet au **repos** ;
  - `subXX_hi.txt` : sujet pendant le **test multitâche SIMKAP**.
- Dans chaque fichier : une ligne par échantillon, 14 colonnes dans cet ordre :
  `AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4`.
- `ratings.txt` : `numéro_sujet, note_repos, note_test` (charge ressentie de 1 à 9). **Notes absentes pour les sujets 5, 24 et 42.**
- À vérifier sur les vrais fichiers avant de coder : le séparateur de colonnes et la présence d'un décalage continu (offset) dans les valeurs, typique des casques Emotiv.

**Il n'y a pas de label de fatigue** : on mesure la charge mentale, pas la fatigue.

## 4. Architecture

### Version minimale (MVP, en cours)

```
Fichiers STEW (R2: raw/stew/)
      │
      ▼
[Simulateur]  rejoue les casques, 1 paquet = 1 s de signal
      │  fichiers JSON Lines
      ▼
[R2: bronze/]  données brutes telles que reçues
      │
      ▼
[Spark ETL]  dédoublonnage, nettoyage, filtrage
      │
      ▼
[R2: silver/]  échantillons propres, un par ligne
      │
      ▼
[Spark ETL]  fenêtres de 4 s + features + label
      │
      ▼
[R2: gold/]  une ligne par fenêtre, prête pour le ML
      │
      ▼
[Entraînement LightGBM]  →  [R2: models/]
```

### Version finale (après le MVP, hors périmètre actuel)

Le simulateur publiera dans **Kafka (Aiven, offre gratuite)** au lieu d'écrire des fichiers ; Spark Structured Streaming consommera le topic ; les features, prédictions et alertes seront chargées dans **Neon Postgres** ; un **tableau de bord Streamlit** affichera les jauges de charge et les métriques du pipeline.

## 5. Outils

| Rôle | Outil | Statut |
|---|---|---|
| Écriture du code | VS Code + Claude Code | MVP |
| Exécution | Google Colab dans le navigateur (runtime CPU) | MVP |
| Transport du code vers Colab | GitHub (`git clone` + `pip install -e`) | MVP |
| Data lake | Cloudflare R2 (compatible S3, 10 Go gratuits) | MVP |
| Traitement | PySpark sur Colab | MVP |
| Modèle | LightGBM + scikit-learn | MVP |
| Broker de messages | Aiven for Apache Kafka (gratuit) | Plus tard |
| Base relationnelle | Neon Postgres (gratuit) | Plus tard |
| Tableau de bord | Streamlit | Plus tard |

## 6. Organisation du data lake (bucket R2)

```
raw/stew/                                    fichiers STEW d'origine (lecture seule)
bronze/date=YYYY-MM-DD/subject_id=<id>/      paquets bruts, JSON Lines
silver/eeg_samples/                          Parquet, partitionné par subject_id
gold/window_features/                        Parquet, partitionné par subject_id
models/<version>/                            modèle + métadonnées JSON
```

En développement local, la même arborescence est reproduite dans un dossier (`LAKE_MODE=local`).

## 7. Spécifications du MVP, étape par étape

### Étape 0 — Mise en place

- Dépôt GitHub, `pyproject.toml`, `.env.example`, `config.py`.
- `config.py` est le seul endroit qui lit la configuration : `.env` en local, `google.colab.userdata` sur Colab.
- Constantes centralisées : `FS = 128`, `CHANNELS`, `WINDOW_SEC = 4`, `BANDS`, `DEMO_SUBJECTS`.

**Terminé quand** : le paquet s'installe sur Colab et `config` charge les secrets R2.

### Étape 1 — Import des données (`dataset.py`)

- `load_recording(subject_id, condition) -> pd.DataFrame` : 19 200 lignes × 14 colonnes nommées.
- `load_ratings() -> pd.DataFrame` : `subject_id, rating_rest, rating_test`, avec valeurs manquantes explicites pour 5, 24, 42.
- Lecture depuis le dossier local ou depuis R2 selon `LAKE_MODE`.
- **Répartition des sujets** : 10 sujets de démo tirés une fois pour toutes (graine fixe), écrits en dur dans `DEMO_SUBJECTS`. Ils ne servent **jamais** à l'entraînement.

**Terminé quand** : on affiche le signal d'un sujet et le tableau des notes.

### Étape 2 — Simulateur d'ingestion (`simulator.py`, `sinks.py`)

Rôle : imiter des casques qui émettent en direct.

- Rejoue un ou plusieurs sujets ; pour chaque sujet, la session de repos puis la session multitâche.
- Découpe le signal en **paquets d'une seconde** (128 échantillons × 14 canaux) au format du contrat de données (section 8).
- Paramètre `speed` : `1.0` = temps réel, `10.0` = dix fois plus vite, `0` = aussi vite que possible.
- Plusieurs sujets en parallèle (un thread par casque).
- Les paquets sont regroupés par lots (`batch_size`, défaut 5) et chaque lot est écrit comme un fichier JSON Lines dans `bronze/`.
- Option `duplicate_rate` (défaut 0) : renvoie aléatoirement certains paquets en double, pour tester le dédoublonnage de l'ETL.
- La destination est un **sink interchangeable** : `LocalSink` et `R2Sink` maintenant, `KafkaSink` plus tard, sans modifier le simulateur.

**Terminé quand** : les fichiers JSON Lines apparaissent dans `bronze/` sur R2 et le nombre de paquets correspond à la durée rejouée.

### Étape 3 — Nettoyage et transformation Spark (`etl.py`, `features.py`)

**Bronze → silver**
1. Lecture du JSON avec un **schéma explicite**.
2. Dédoublonnage sur `(subject_id, condition, seq)`.
3. Explosion des paquets : une ligne par échantillon, avec `sample_idx = seq × 128 + position`.
4. Par session (`applyInPandas` groupé par `subject_id, condition`) : retrait de l'offset, filtre passe-bande 1–40 Hz, filtre coupe-bande 50 Hz.
5. Écriture en Parquet dans `silver/eeg_samples/`.

**Silver → gold**
1. `window_id = sample_idx // (FS × WINDOW_SEC)` ; fenêtres de 4 s (512 échantillons), sans chevauchement ; les fenêtres incomplètes sont écartées.
2. Par fenêtre (`applyInPandas` groupé par `subject_id, condition, window_id`), appel de `features.py` :
   - puissance (log, méthode de Welch) de chaque canal dans 5 bandes : delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–40 Hz → 70 features ;
   - `theta_alpha_ratio` : theta frontal (AF3, AF4, F3, F4) moins alpha pariétal/occipital (P7, P8, O1, O2), en échelle log ;
   - `engagement_index` : beta / (alpha + theta) ;
   - `artifact_flag` : amplitude crête à crête au-delà d'un seuil configurable (clignements, mouvements).
3. Ajout des labels : `label = 1` si `condition == "hi"`, sinon `0` ; jointure avec les notes (`rating`).
4. Écriture en Parquet dans `gold/window_features/`.

`features.py` est en **numpy/scipy pur, sans Spark** : la même fonction sert à l'ETL, à l'entraînement et plus tard à l'inférence en direct.

**Terminé quand** : gold contient environ 37 fenêtres par session (150 s / 4 s), sans doublons, avec labels.

### Étape 4 — Entraînement (`train.py`)

- Tâche : **repos vs multitâche** (classification binaire). La probabilité prédite « multitâche » sert d'indice de charge entre 0 et 1.
- Données : gold, sujets d'entraînement uniquement.
- Validation croisée **par sujet** (`GroupKFold`, 5 plis) ; métriques : AUC et précision équilibrée (moyenne et écart-type).
- Comparaison : modèle naïf (classe majoritaire), régression logistique, LightGBM.
- Évaluation finale séparée sur les **sujets de démo**.
- Sauvegarde dans `models/v1/` : le modèle (`joblib`) et un fichier `metadata.json` (liste ordonnée des features, date, scores, sujets d'entraînement).

**Terminé quand** : un score AUC par sujet est affiché et le modèle est enregistré sur R2.

## 8. Contrat de données (paquet émis par le simulateur)

```json
{
  "subject_id": "sub01",
  "condition": "hi",
  "seq": 12,
  "event_time": "2026-11-30T16:00:12.000Z",
  "emitted_at": "2026-11-30T16:00:12.031Z",
  "fs": 128,
  "channels": ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"],
  "samples": [[14 valeurs], ... 128 lignes ...]
}
```

- `seq` : numéro du paquet dans la session, à partir de 0 ; sert au dédoublonnage et à repérer les paquets manquants.
- `event_time` : heure simulée de captation (début de session + `seq` secondes), en UTC.
- `emitted_at` : heure réelle d'envoi ; servira plus tard à mesurer la latence.
- Tout changement de ce contrat doit être signalé explicitement : il impacte simulateur et ETL.

## 9. Après le MVP (feuille de route, ne rien en coder sans demande)

1. Remplacer l'écriture de fichiers par **Kafka (Aiven)** : topics `eeg.raw`, `eeg.dlq`, `eeg.alerts` ; clé de message = `subject_id`.
2. **Spark Structured Streaming** avec checkpoints : reprise après panne sans perte ni doublon.
3. **Injection d'incidents** dans le simulateur : retards, désordre, messages corrompus, coupures.
4. **Neon Postgres** : tables `subjects`, `sessions`, `calibration`, `window_features`, `predictions`, `alerts`, `pipeline_metrics`, écritures idempotentes (`ON CONFLICT`).
5. **Calibration par sujet** sur ses 60 premières secondes de repos.
6. **Inférence en direct** : lissage sur 30 s, alerte avec hystérésis (déclenchement au-dessus de 0,7 pendant 60 s, arrêt sous 0,5).
7. **Supervision** : latence de bout en bout, débit, retard du consommateur, taux de rejet, complétude.
8. **Tableau de bord Streamlit** et scénario de démo (panne du consommateur puis reprise).

## 10. Limites connues (à documenter dans le rapport)

- Une seule note par enregistrement : toutes les fenêtres d'une session héritent du même label.
- Seulement 48 sujets.
- Casque grand public, signal bruité.
- Risque que le modèle détecte le mouvement (plus fréquent pendant le test) plutôt que la charge mentale : à vérifier en retirant les canaux frontaux et la bande gamma.
- Colab gratuit : sessions limitées dans le temps et interruptibles ; aucune donnée importante ne doit rester sur le disque du runtime.

---

# PARTIE 2 — RÈGLES DE TRAVAIL POUR CLAUDE CODE

## Environnement d'exécution

- Le code est écrit dans VS Code puis poussé sur GitHub ; il est exécuté dans **Colab, dans le navigateur**, notebooks ouverts depuis GitHub.
- Les secrets (R2, Kaggle) sont déclarés dans l'onglet « Secrets » de Colab ; les modifications faites dans Colab ne reviennent pas dans le dépôt (copie Drive) : tout changement de code passe par VS Code + `git push`.
- **Le runtime Colab ne voit pas les fichiers locaux** : le code y arrive par GitHub, les données par R2.
- **PySpark ne tourne que sur Colab.** Ne jamais lancer Spark en local ; pour le code Spark, fournir une cellule de notebook prête à exécuter sur un petit échantillon.
- Le code non Spark doit aussi fonctionner en local avec `LAKE_MODE=local`.
- Runtime **CPU** : ne pas écrire de code qui suppose un GPU.
- Toutes les sorties vont sur R2 (ou le dossier local en développement), jamais seulement dans `/content`.

## Structure du dépôt

```
src/eeg_pipeline/
  config.py      # configuration et constantes, seul point de lecture des secrets
  dataset.py     # lecture des fichiers STEW et des notes
  sinks.py       # destinations du simulateur : LocalSink, R2Sink (KafkaSink plus tard)
  simulator.py   # rejoue les casques
  features.py    # features d'une fenêtre, numpy/scipy pur
  etl.py         # transformations Spark bronze → silver → gold
  train.py       # entraînement et évaluation
notebooks/
  01_simulateur.ipynb
  02_etl_spark.ipynb
  03_entrainement.ipynb
tests/           # pytest, hors Spark
```

**La logique vit dans `src/`, les notebooks ne font qu'orchestrer** (cellules courtes, pas de logique métier).

## Règles de code

- Lisibilité avant astuce : fonctions courtes, une seule responsabilité, noms explicites.
- Identifiants en anglais, **commentaires et docstrings en français**.
- Type hints sur toutes les fonctions publiques ; docstring d'une ligne par fonction publique.
- **Commentaires succincts** qui expliquent le *pourquoi*, jamais une paraphrase du code.
- Pas de valeur magique : constantes nommées dans `config.py`.
- `pathlib.Path` pour les chemins, `logging` plutôt que `print` dans les modules.
- Aucun effet de bord à l'import (pas de connexion ni de lecture de fichier).
- Pas de code mort, pas de blocs commentés.
- `ruff format` puis `ruff check` avant de considérer une tâche terminée.

Style attendu :

```python
def band_power(signal: np.ndarray, fs: int, band: tuple[float, float]) -> float:
    """Puissance du signal dans une bande de fréquences (méthode de Welch)."""
    freqs, psd = welch(signal, fs=fs, nperseg=fs)
    mask = (freqs >= band[0]) & (freqs < band[1])
    # Échelle log : les puissances EEG varient sur plusieurs ordres de grandeur
    return float(np.log(psd[mask].sum() + 1e-12))
```

## Secrets

- Jamais de clé, mot de passe ou URL de connexion dans le code, les notebooks ou les commits.
- `.env` dans `.gitignore` ; `.env.example` liste les variables sans valeurs :
  `LAKE_MODE`, `LOCAL_LAKE_DIR`, `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`.

## Conventions Spark

- API DataFrame uniquement, **schémas explicites** à la lecture.
- Pas de `collect()` ni `toPandas()` sur un gros volume.
- Features calculées via `applyInPandas` en appelant `features.py`.
- Écritures idempotentes : relancer un job ne crée pas de doublons (écrasement dynamique des partitions).
- Accès R2 via `s3a` : la version de `hadoop-aws` doit correspondre à la version de Hadoop embarquée par PySpark ; la vérifier, ne pas la deviner.

## ML : règles impératives

- Les `DEMO_SUBJECTS` ne servent jamais à l'entraînement.
- Validation par sujet (`GroupKFold`) ; jamais de fenêtres d'un même sujet à la fois en entraînement et en test.
- Normalisations apprises sur l'entraînement uniquement.
- Notes manquantes (sujets 5, 24, 42) gérées explicitement, jamais remplacées en silence.

## Tests

- `pytest` pour dataset, simulateur (avec `LocalSink`) et features.
- Features testées sur signaux synthétiques (une sinusoïde à 10 Hz doit donner une puissance alpha dominante).
- Pour Spark : cellule de vérification dans le notebook sur un ou deux sujets.

## Façon de travailler

1. Respecter le périmètre du MVP (sections 7 et 9).
2. Lire les modules concernés avant de modifier.
3. Pour une tâche de plus de quelques lignes, annoncer brièvement le plan, puis coder.
4. Petits changements ciblés ; ne pas réécrire ce qui n'est pas concerné.
5. Demander avant d'ajouter une dépendance.
6. Terminer par `ruff format`, `ruff check`, `pytest`, puis résumer en quelques lignes ce qui a changé et comment le tester sur Colab.

## Commandes utiles

```bash
pip install -e ".[dev]"     # installation locale
ruff format && ruff check   # formatage et lint
pytest                      # tests hors Spark
```

Première cellule de chaque notebook Colab :

```python
!git clone https://github.com/dayzell/EEG_Mental_Charge.git eeg-workload  # ou git pull s'il existe
%pip install -q -e eeg-workload
```

Ouvrir un notebook : `https://colab.research.google.com/github/dayzell/EEG_Mental_Charge/blob/main/notebooks/<notebook>.ipynb`
