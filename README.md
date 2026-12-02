<p align="center"><img src="app/assets/pensor_logo.png" alt="pensor" height="40"></p>

# Détecteur de surcharge mentale en temps réel (EEG)

Projet étudiant du cours **« Data dans le Cloud »**. Un casque EEG envoie l'activité cérébrale d'une personne en continu. Le système estime sa **charge mentale** et la prévient quand elle approche de la surcharge.

Nous n'avons pas de vrais casques : nous **rejouons un dataset public**, comme si les signaux arrivaient en direct. L'évaluation porte avant tout sur la **chaîne de données** : ingestion, data lake, transformation Spark. Le modèle de machine learning est la dernière brique et reste volontairement simple.

Tout tourne dans le cloud, avec des **services gratuits** uniquement :

| Rôle | Outil |
|---|---|
| Data lake | Cloudflare R2 (compatible S3) |
| Exécution | Google Colab, dans le navigateur |
| Traitement | PySpark |
| Modèle | LightGBM et scikit-learn |
| Tableau de bord | Streamlit Community Cloud |

## Le dataset : STEW

**STEW (Simultaneous Task EEG Workload)** est disponible gratuitement sur IEEE DataPort, avec un compte IEEE.

- **48 sujets**, casque grand public Emotiv EPOC, **14 canaux** à **128 Hz**.
- Deux enregistrements de **2,5 minutes** par sujet :
  - `lo` : sujet **au repos** ;
  - `hi` : sujet pendant le **test multitâche SIMKAP**.
- `ratings.txt` donne la charge ressentie de chaque sujet, notée de 1 à 9. Les notes manquent pour les sujets 5, 24 et 42.

Le dataset ne contient pas de label de fatigue : on mesure la **charge mentale**, pas la fatigue.

## Architecture

```mermaid
flowchart TD
    A["Fichiers STEW<br/>R2 : raw/stew/"] --> B["Simulateur<br/>1 paquet = 1 s de signal, un thread par casque"]
    B -- "JSON Lines" --> C["R2 : bronze/<br/>paquets bruts"]
    C --> D["Spark ETL<br/>dédoublonnage, retrait de l'offset, filtres 1–40 Hz et 50 Hz"]
    D --> E["R2 : silver/<br/>un échantillon par ligne (Parquet)"]
    E --> F["Spark ETL<br/>fenêtres de 4 s, 72 features, label"]
    F --> G["R2 : gold/<br/>une ligne par fenêtre (Parquet)"]
    G --> H["Entraînement LightGBM<br/>validation croisée par sujet"]
    H --> I["R2 : models/v1/"]
    I --> J["Tableau de bord Streamlit<br/>détecteur en direct"]
```

### Organisation du data lake (bucket R2)

```
raw/stew/                                  fichiers STEW d'origine (lecture seule)
bronze/date=YYYY-MM-DD/subject_id=<id>/    paquets bruts, JSON Lines
silver/eeg_samples/                        Parquet, partitionné par subject_id
gold/window_features/                      Parquet, partitionné par subject_id
models/v1/                                 modèle (joblib) et metadata.json
```

## Les étapes de la chaîne

### 1. Simulateur d'ingestion

Code : `simulator.py` et `sinks.py`.

- Le simulateur rejoue chaque sujet comme un casque qui émet en direct : la session de repos d'abord, puis la session multitâche.
- Le signal est découpé en **paquets d'une seconde** (128 échantillons × 14 canaux). Chaque paquet porte un numéro `seq`, l'heure simulée de captation (`event_time`) et l'heure réelle d'envoi (`emitted_at`).
- Plusieurs casques émettent en parallèle, un thread par sujet.
- Le paramètre `speed` règle la vitesse : `1.0` = temps réel, `10.0` = dix fois plus vite, `0` = le plus vite possible.
- Les paquets sont écrits par lots dans `bronze/`, en fichiers JSON Lines.
- L'option `duplicate_rate` renvoie certains paquets en double. Elle sert à vérifier que l'ETL les élimine.
- La destination est interchangeable : `LocalSink` (dossier local) ou `R2Sink`. Un `KafkaSink` pourra s'ajouter sans toucher au simulateur.

### 2. ETL Spark

Code : `etl.py`, qui appelle `features.py`.

**Bronze → silver**
1. Lecture du JSON avec un schéma explicite.
2. Dédoublonnage sur `(subject_id, condition, seq)`.
3. Explosion des paquets : une ligne par échantillon.
4. Nettoyage par session : retrait de l'offset du casque (environ 4 000 µV), filtre passe-bande 1–40 Hz, filtre coupe-bande 50 Hz.

**Silver → gold**
1. Découpage en fenêtres de **4 s** (512 échantillons), sans chevauchement. On obtient 37 fenêtres par session.
2. Calcul de **72 features** par fenêtre :
   - la puissance de chaque canal dans 5 bandes (delta, theta, alpha, beta, gamma), par la méthode de Welch, en échelle log : 70 features ;
   - le rapport theta frontal / alpha postérieur ;
   - l'indice d'engagement β / (α + θ).
3. Ajout d'un indicateur d'artefact, pour les clignements et les mouvements.
4. Ajout du label : `1` pour une fenêtre multitâche, `0` pour le repos. Jointure avec les notes ressenties.

Les écritures sont **idempotentes** : relancer un job écrase les partitions concernées, sans créer de doublons.

`features.py` est écrit en numpy/scipy pur, sans Spark. La même fonction sert donc à l'ETL, à l'entraînement et au détecteur en direct.

### 3. Entraînement

Code : `train.py`.

- **Tâche** : distinguer le repos du multitâche (classification binaire). La probabilité « multitâche » prédite sert d'**indice de charge**, entre 0 et 1.
- **Sujets de démo** : 10 sujets, tirés une fois pour toutes, sont mis de côté. Ils ne servent **jamais** à l'entraînement et sont évalués séparément à la fin.
- **Validation croisée par sujet** (`GroupKFold`, 5 plis) : les fenêtres d'un même sujet ne sont jamais à la fois dans l'entraînement et dans le test.
- **Comparaison** de trois modèles : modèle naïf (classe majoritaire), régression logistique, LightGBM.

| Modèle (validation croisée par sujet) | AUC | Précision équilibrée |
|---|---|---|
| Modèle naïf | 0,50 | 0,50 |
| LightGBM | 0,77 ± 0,10 | 0,71 ± 0,08 |

Le modèle est enregistré dans `models/v1/` avec un fichier `metadata.json`. Celui-ci contient :
- la liste ordonnée des features ;
- les scores, dont ceux obtenus sur les sujets de démo ;
- la liste des sujets d'entraînement ;
- la date d'entraînement.

### 4. Tableau de bord : détecteur en direct

Code : `live.py`, `app/`.

Le tableau de bord rejoue la séance d'un **sujet de démo jamais vu à l'entraînement**. Il utilise le même moteur que le ferait un vrai détecteur en direct.

- **Un paquet par seconde.** Le détecteur ne voit que le passé : filtre causal sur les 16 dernières secondes. Toutes les 4 s, une nouvelle fenêtre passe dans le modèle.
- **Le cerveau s'anime.** Chaque électrode s'éclaire selon son activité récente, comparée à son propre historique. On peut choisir la bande de fréquence affichée.
- **Quatre jauges :**
  - la charge instantanée et la charge lissée sur 30 s, toutes deux prédites par le modèle LightGBM ;
  - le rapport theta/alpha et l'indice d'engagement, calculés directement sur le signal.
- **Alerte de surcharge.** Elle se déclenche quand la charge lissée reste au-dessus de 0,7 pendant 60 s. Elle s'arrête quand la charge redescend sous 0,5.
- **Courbe de charge.** Elle montre toute la séance : repos de 0 à 150 s, puis multitâche de 150 à 300 s.

L'analyse de la séance est faite en Python au chargement. Elle est ensuite rejouée dans le navigateur avec Plotly.js : les graphiques se mettent à jour sur place, sans clignotement.

## Structure du dépôt

```
src/eeg_pipeline/
  config.py        configuration et constantes, seul point de lecture des secrets
  lake.py          accès au data lake (dossier local ou R2)
  dataset.py       lecture des fichiers STEW et des notes
  sinks.py         destinations du simulateur : LocalSink, R2Sink
  simulator.py     rejoue les casques
  features.py      features d'une fenêtre (numpy/scipy pur)
  etl.py           transformations Spark bronze → silver → gold
  train.py         entraînement et évaluation
  live.py          détecteur en direct : filtrage causal, lissage, alerte
notebooks/
  01_simulateur.ipynb      import des données et ingestion vers bronze
  02_etl_spark.ipynb       bronze → silver → gold
  03_entrainement.ipynb    entraînement et sauvegarde du modèle
app/
  streamlit_app.py         page Streamlit
  player.py, player.html   lecteur de séance côté navigateur
tests/                     tests pytest (hors Spark)
```

La logique vit dans `src/`. Les notebooks ne font qu'orchestrer.

## Lancer le projet

### Prérequis

1. Un compte Cloudflare avec un bucket R2 et un jeton d'API R2.
2. Les fichiers STEW, téléchargés depuis IEEE DataPort puis déposés dans `raw/stew/` sur le bucket.

### Sur Google Colab (la chaîne complète)

1. Dans l'onglet **Secrets** de Colab (icône 🔑), déclarer ces variables et activer « Accès au notebook » :
   `LAKE_MODE` (= `r2`), `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`.
2. Ouvrir les notebooks dans l'ordre :
   - [01 — Simulateur](https://colab.research.google.com/github/dayzell/EEG_Mental_Charge/blob/main/notebooks/01_simulateur.ipynb)
   - [02 — ETL Spark](https://colab.research.google.com/github/dayzell/EEG_Mental_Charge/blob/main/notebooks/02_etl_spark.ipynb)
   - [03 — Entraînement](https://colab.research.google.com/github/dayzell/EEG_Mental_Charge/blob/main/notebooks/03_entrainement.ipynb)
3. La première cellule de chaque notebook clone ce dépôt et installe le paquet. Un runtime CPU gratuit suffit.

### En local (hors Spark)

```bash
pip install -e ".[dev,app]"
cp .env.example .env              # puis remplir les valeurs (jamais commité)
pytest                            # tests du dataset, du simulateur, des features et du détecteur
streamlit run app/streamlit_app.py
```

Avec `LAKE_MODE=local`, la même arborescence que sur R2 est reproduite dans un dossier local. PySpark ne tourne que sur Colab.

### Déployer le tableau de bord (Streamlit Community Cloud)

1. Créer une app pointant vers ce dépôt, avec le fichier principal `app/streamlit_app.py`.
2. Dans **Advanced settings → Secrets**, renseigner les variables R2. Un jeton R2 **en lecture seule** suffit.
3. L'app lit le modèle dans `models/v1/` et les signaux dans `raw/stew/`.

## Limites connues

- **Un seul label par enregistrement.** Toutes les fenêtres d'une session héritent du même label, alors que la charge varie sans doute au cours du test.
- **Seulement 48 sujets**, enregistrés avec un casque grand public au signal bruité.
- **Risque de détecter le mouvement plutôt que la charge mentale**, car on bouge plus pendant le test. Pour le contrôler, on réentraîne le modèle sans les canaux frontaux ni la bande gamma : le score baisse un peu mais reste nettement au-dessus du hasard.
- **Seuil d'artefact trop bas.** Avec 150 µV crête à crête, l'indicateur d'artefact se déclenche sur une majorité de fenêtres : ce seuil est à ajuster.
- **Colab gratuit.** Les sessions sont limitées dans le temps et peuvent être interrompues. C'est pourquoi toutes les sorties sont écrites sur R2.

## Suite prévue

- Remplacer l'écriture de fichiers par **Kafka (Aiven)** et Spark Structured Streaming, avec reprise après panne.
- Injecter des incidents dans le simulateur : retards, désordre, messages corrompus, coupures.
- Stocker les features, les prédictions et les alertes dans **Neon Postgres**.
- Calibrer le modèle pour chaque sujet sur ses 60 premières secondes de repos.
- Afficher les métriques du pipeline dans le tableau de bord : latence, débit, complétude.
