# CardioFed AI — Détection des anomalies cardiaques par apprentissage fédéré

**Projet universitaire — Master d'Excellence ADIA**  
**Module : Systèmes distribués — Année universitaire 2026**

CardioFed AI est une application expérimentale de détection des anomalies cardiaques reposant sur l'apprentissage fédéré (_Federated Learning_). Le projet combine PyTorch, Flower, Streamlit et Docker afin de concevoir, entraîner, évaluer et déployer un modèle global à partir de quatre clients distribués.

---

# Sommaire

1. [Présentation du projet](#1-présentation-du-projet)
2. [Objectifs](#2-objectifs)
3. [Technologies utilisées](#3-technologies-utilisées)
4. [Jeux de données](#4-jeux-de-données)
5. [Préparation et prétraitement](#5-préparation-et-prétraitement)
6. [Architecture du système](#6-architecture-du-système)
7. [Modèle de détection](#7-modèle-de-détection)
8. [Apprentissage fédéré avec Flower](#8-apprentissage-fédéré-avec-flower)
9. [Interface utilisateur Streamlit](#9-interface-utilisateur-streamlit)
10. [Résultats expérimentaux](#10-résultats-expérimentaux)
11. [Coûts de communication](#11-coûts-de-communication)
12. [Déploiement Docker](#12-déploiement-docker)
13. [Structure du projet](#13-structure-du-projet)
14. [Installation locale](#14-installation-locale)
15. [Lancement de Streamlit](#15-lancement-de-streamlit)
16. [Reproduction de l'apprentissage fédéré](#16-reproduction-de-lapprentissage-fédéré)
17. [Évaluation et tests](#17-évaluation-et-tests)
18. [Exécution avec Docker Compose](#18-exécution-avec-docker-compose)
19. [Persistance des modèles et des résultats](#19-persistance-des-modèles-et-des-résultats)
20. [Limites et perspectives](#20-limites-et-perspectives)
21. [Équipe et contributions](#21-équipe-et-contributions)
22. [Avertissement](#22-avertissement)

---

# 1. Présentation du projet

CardioFed AI est un prototype universitaire de détection des anomalies cardiaques basé sur l'apprentissage fédéré.

L'objectif principal est d'entraîner un modèle de détection d'anomalies à partir de plusieurs clients distribués, sans centraliser leurs fichiers de données brutes pendant la phase d'entraînement fédéré.

Le système repose sur quatre clients représentant quatre établissements du jeu de données UCI Heart Disease :

- Cleveland
- Hungarian
- Switzerland
- VA Long Beach

Chaque client effectue un entraînement local sur ses propres données. Un serveur central utilise la stratégie FedAvg (_Federated Averaging_) pour agréger les paramètres des modèles locaux et construire un modèle global.

Le modèle global est ensuite utilisé par une application web interactive développée avec Streamlit.

Le projet intègre également Docker et Docker Compose afin de faciliter l'exécution des différents composants dans des conteneurs indépendants.

# 2. Objectifs

Les principaux objectifs du projet sont :

- Concevoir une architecture d'apprentissage distribué.
- Préparer et répartir les données entre quatre clients.
- Développer un autoencodeur avec PyTorch.
- Mettre en place un apprentissage fédéré avec Flower.
- Agréger les paramètres locaux avec FedAvg.
- Détecter les observations potentiellement anormales.
- Optimiser le seuil de détection.
- Évaluer les performances individuelles et globales.
- Étudier les coûts de communication.
- Développer une interface web interactive avec Streamlit.
- Conteneuriser les composants avec Docker.
- Faciliter la reproductibilité des expériences.

# 3. Technologies utilisées

| Technologie    | Utilisation                            |
| -------------- | -------------------------------------- |
| Python 3.12    | Langage principal                      |
| PyTorch        | Construction et entraînement du modèle |
| Flower         | Apprentissage fédéré                   |
| Scikit-learn   | Prétraitement et évaluation            |
| NumPy          | Calcul numérique                       |
| Pandas         | Traitement des données                 |
| Joblib         | Sauvegarde des préprocesseurs          |
| Streamlit      | Interface utilisateur                  |
| Plotly         | Visualisations interactives            |
| Graphviz       | Diagrammes                             |
| Docker         | Conteneurisation                       |
| Docker Compose | Orchestration des services             |
| Git et GitHub  | Gestion du code source                 |

Les dépendances principales sont définies dans `requirements.txt`.

Les dépendances utilisées pour la construction de l'image Docker sont verrouillées dans `requirements-lock-docker.txt`.

# 4. Jeux de données

Le projet utilise le jeu de données public **UCI Heart Disease**.

Source : [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

Les données sont réparties entre quatre clients :

- Cleveland
- Hungarian
- Switzerland
- VA Long Beach

La variable cible originale est transformée en classification binaire :

- `0` : observation normale.
- `1` : observation anormale.

## Répartition des données préparées

| Ensemble     | Nombre d'échantillons |
| ------------ | --------------------: |
| Entraînement |                   587 |
| Validation   |                   148 |
| Test         |                   185 |
| **Total**    |               **920** |

Chaque observation contient 26 valeurs :

- 13 caractéristiques médicales préparées.
- 13 indicateurs de valeurs manquantes.

# 5. Préparation et prétraitement des données

La préparation des données est organisée dans le dossier `preprocessing/`.

## 5.1. prepare_data.py

Ce script assure :

- La lecture des fichiers sources du dossier `dataset/`.
- L'extraction des caractéristiques et de la variable cible.
- La transformation de la cible en deux classes.
- La génération des fichiers CSV pour les quatre clients.

Les fichiers sont enregistrés dans :

```text
clients/<client>/heart_disease.csv
```

## 5.2. prepare_clients.py

Ce script réalise :

- Le nettoyage des données.
- Le traitement des valeurs manquantes.
- La préparation des caractéristiques.
- La normalisation.
- La création des indicateurs de valeurs manquantes.
- La division des données en ensembles d'entraînement, de validation et de test.
- La sauvegarde des données préparées.

Certaines valeurs égales à zéro sont considérées comme manquantes dans les sources utilisées :

- `chol` pour Switzerland et VA.
- `trestbps` pour VA.

Le prétraitement produit 26 valeurs par observation.

La répartition utilisée est :

- 64 % pour l'entraînement.
- 16 % pour la validation.
- 20 % pour le test.

Les préprocesseurs sont sauvegardés dans `preprocessor.joblib` et les données numériques au format `.npy`.

Chaque client possède ses propres fichiers préparés :

```text
clients/
├── cleveland/
│   └── prepared/
├── hungarian/
│   └── prepared/
├── switzerland/
│   └── prepared/
└── va/
    └── prepared/
```

## 5.3. verify_prepared.py

Ce script permet de vérifier les données préparées avant leur utilisation par les clients fédérés.

**Point méthodologique important :** dans l'implémentation actuelle, la normalisation est calculée à partir des données d'entraînement des quatre clients réunies. Le prétraitement utilise donc des données regroupées avant la phase fédérée. Le système ne garantit pas une confidentialité complète de bout en bout.

# 6. Architecture du système

Le système comprend quatre clients fédérés, un serveur central Flower et une interface Streamlit.

## Architecture générale

```mermaid
flowchart TB
    subgraph CLIENTS["Environnements clients"]
        C1["Client Cleveland"]
        C2["Client Hungarian"]
        C3["Client Switzerland"]
        C4["Client VA"]
    end

    subgraph FED["Serveur central"]
        S["Serveur Flower"]
        A["Agrégation FedAvg"]
        M["Modèle global PyTorch"]
        S --> A
        A --> M
    end

    C1 <--> S
    C2 <--> S
    C3 <--> S
    C4 <--> S

    M --> I["Application Streamlit"]
    P["Préprocesseurs"] --> I
    R["Résultats expérimentaux"] --> I
```

## Configuration expérimentale

| Paramètre                   | Valeur        |
| --------------------------- | ------------- |
| Nombre de clients           | 4             |
| Stratégie d'agrégation      | FedAvg        |
| Nombre de rounds configurés | 20            |
| Epochs locales par round    | 2             |
| Batch size                  | 16            |
| Learning rate               | 0.0005        |
| Dimension d'entrée          | 26            |
| Dimension latente           | 8             |
| Communication               | Flower / gRPC |

# 7. Modèle de détection des anomalies

Le modèle utilisé est un autoencodeur (_Autoencoder_) développé avec PyTorch dans :

```text
model/autoencoder.py
```

## Architecture du modèle

```text
Entrée       Encodeur       Latent       Décodeur       Sortie

  26    -->     16     -->     8     -->     16    -->     26
```

Le modèle comporte 1 154 paramètres.

## Principe de fonctionnement

L'autoencodeur est entraîné uniquement sur les observations normales.

Il apprend à reconstruire les observations reçues. L'écart entre les valeurs initiales et les valeurs reconstruites est calculé avec la fonction _Mean Squared Error (MSE)_.

L'erreur de reconstruction représente le score d'anomalie.

Une erreur importante indique que l'observation s'éloigne des profils normaux appris par le modèle.

## Seuil de détection

Le seuil obtenu lors de l'expérience documentée est :

```text
0.257748007774353
```

La décision est prise selon la règle suivante :

| Condition      | Décision                 |
| -------------- | ------------------------ |
| Erreur ≤ seuil | Aucune anomalie détectée |
| Erreur > seuil | Anomalie détectée        |

Ce seuil correspond à l'expérience évaluée et doit être recalculé après un nouvel entraînement.

# 8. Apprentissage fédéré avec Flower

L'apprentissage fédéré est organisé autour de deux fichiers principaux :

```text
server/server.py
clients/federated_client.py
```

## Fonctionnement

1. Le serveur initialise le modèle global.
2. Les quatre clients se connectent au serveur.
3. Le serveur distribue les paramètres globaux.
4. Chaque client entraîne localement son modèle.
5. Les clients transmettent leurs paramètres actualisés au serveur.
6. Le serveur agrège les paramètres avec FedAvg.
7. Le modèle global est redistribué aux clients.
8. Le processus se répète pendant les rounds configurés.

Les fichiers contenant les données brutes ne sont pas transmis au serveur pendant l'entraînement.

## Fichiers principaux

| Fichier                       | Fonction                     |
| ----------------------------- | ---------------------------- |
| `server/server.py`            | Coordination et agrégation   |
| `clients/federated_client.py` | Entraînement local fédéré    |
| `clients/train_local.py`      | Entraînement local classique |
| `model/autoencoder.py`        | Architecture du modèle       |

Le modèle global est sauvegardé dans :

```text
models/global_autoencoder.pth
```

Des checkpoints intermédiaires sont également disponibles dans le dossier `models/`.

# 9. Interface utilisateur Streamlit

L'application est développée dans le dossier `interface/`.

Le fichier principal est :

```text
interface/app.py
```

Elle comporte cinq pages principales :

| Page                 | Fonctionnalités                                   |
| -------------------- | ------------------------------------------------- |
| Vue générale         | Tableau de bord et statistiques                   |
| Prédiction           | Saisie des 13 caractéristiques et détection       |
| Apprentissage fédéré | Architecture, clients et coûts de communication   |
| Performances         | Métriques, graphiques et matrices de confusion    |
| À propos             | Présentation du projet et informations techniques |

## Fonctionnement de la prédiction

L'utilisateur saisit les 13 caractéristiques médicales originales.

L'application applique le prétraitement, construit les 26 valeurs attendues par le modèle, calcule l'erreur de reconstruction et la compare au seuil de détection.

Le résultat affiche :

- L'erreur de reconstruction.
- Le seuil utilisé.
- La décision du modèle.
- Une visualisation interactive.
- Les informations techniques du prétraitement.

# 10. Résultats expérimentaux

Les résultats suivants sont obtenus sur les ensembles de test avec un seuil optimisé à partir des données de validation.

## 10.1. Résultats par client

| Centre      |    Accuracy |   Precision |      Recall |    F1-score |
| ----------- | ----------: | ----------: | ----------: | ----------: |
| Cleveland   |     50.82 % |     48.28 % |    100.00 % |     65.12 % |
| Hungarian   |     77.97 % |     65.38 % |     80.95 % |     72.34 % |
| Switzerland |     92.00 % |     92.00 % |    100.00 % |     95.83 % |
| VA          |     75.00 % |     77.78 % |     93.33 % |     84.85 % |
| **Global**  | **70.27 %** | **66.21 %** | **94.12 %** | **77.73 %** |

## 10.2. Métriques globales complémentaires

| Métrique  | Résultat |
| --------- | -------: |
| Accuracy  |  70.27 % |
| Precision |  66.21 % |
| Recall    |  94.12 % |
| F1-score  |  77.73 % |
| F2-score  |  86.80 % |
| ROC-AUC   |  75.89 % |
| PR-AUC    |  75.93 % |

## 10.3. Matrice de confusion globale

| Classe réelle / prédite | Normale | Anormale |
| ----------------------- | ------: | -------: |
| Normale                 |      34 |       49 |
| Anormale                |       6 |       96 |

Le modèle présente un rappel élevé, mais génère également un nombre important de faux positifs.

La spécificité globale est de 40.96 %.

Ces résultats montrent que le modèle détecte une grande partie des observations anormales, mais qu'il présente encore des difficultés pour identifier correctement certaines observations normales.

## 10.4. Résultats enregistrés

Les résultats sont disponibles dans :

```text
results/
├── global_evaluation.csv
├── global_summary.csv
├── optimized_evaluation.csv
└── docker_experiments/
    ├── experiments_summary.csv
    ├── failure_recovery.csv
    └── model_evaluation.csv
```

Les fichiers expérimentaux Docker documentent les expériences réalisées. Ils ne doivent pas être confondus avec les résultats de l'évaluation globale du modèle.

# 11. Coûts de communication

Le modèle contient 1 154 paramètres, représentant environ 4.51 Kio en Float32.

Pour quatre clients et vingt rounds :

| Indicateur                   |     Valeur |
| ---------------------------- | ---------: |
| Paramètres du modèle         |      1 154 |
| Taille des paramètres        |   4.51 Kio |
| Volume théorique par round   |  36.06 Kio |
| Volume total théorique       | 721.25 Kio |
| Nombre d'échanges de modèles |        160 |

Ces valeurs sont des estimations théoriques. Elles ne comprennent pas les surcoûts réseau, la sérialisation et les messages de contrôle.

# 12. Déploiement avec Docker

Le projet utilise Docker et Docker Compose pour exécuter les composants dans des conteneurs indépendants.

## 12.1. Fichiers Docker

| Fichier                        | Fonction                                                    |
| ------------------------------ | ----------------------------------------------------------- |
| `Dockerfile`                   | Construction de l'image de l'application                    |
| `docker-compose.yml`           | Orchestration des services                                  |
| `.dockerignore`                | Exclusion des fichiers inutiles du contexte de construction |
| `requirements-lock-docker.txt` | Dépendances Docker verrouillées                             |

## 12.2. Image Docker

L'image utilise :

```dockerfile
FROM python:3.12-slim
```

Le Dockerfile :

- Configure l'environnement Python.
- Installe la bibliothèque système `libgomp1`.
- Installe PyTorch CPU depuis son index officiel.
- Installe les autres dépendances verrouillées depuis PyPI.
- Vérifie les dépendances avec `pip check`.
- Copie les fichiers du projet.
- Configure le démarrage de Streamlit.

## 12.3. Services Docker Compose

| Service              | Rôle                  |
| -------------------- | --------------------- |
| `interface`          | Application Streamlit |
| `server`             | Serveur Flower        |
| `client-cleveland`   | Client Cleveland      |
| `client-hungarian`   | Client Hungarian      |
| `client-switzerland` | Client Switzerland    |
| `client-va`          | Client VA             |

## 12.4. Communication entre les services

Les services communiquent sur le réseau Docker :

```text
cardiofed-network
```

Le serveur Flower écoute sur le port `8080`.

Les clients utilisent l'adresse :

```text
server:8080
```

Les clients attendent que le serveur soit opérationnel avant de commencer leur exécution, grâce au mécanisme `healthcheck` et à `depends_on`.

L'interface Streamlit est accessible sur le port `8501`.

## 12.5. Profils Docker

Deux modes d'exécution sont prévus :

**Mode interface**

Exécution de Streamlit seul, sans démarrer le serveur Flower ni les clients.

**Mode training**

Exécution du serveur Flower et des quatre clients fédérés, avec l'interface Streamlit.

## 12.6. Variables d'environnement

| Variable                | Fonction                                   | Valeur par défaut   |
| ----------------------- | ------------------------------------------ | ------------------- |
| `FLOWER_SERVER_ADDRESS` | Adresse du serveur Flower                  | Définie par service |
| `NUM_ROUNDS`            | Nombre de rounds                           | 20                  |
| `TRAINING_DELAY`        | Délai configurable pour les tests de panne | 0                   |

# 13. Structure du projet

```text
Federated-Heart-Disease-Detection/
│
├── clients/
│   ├── cleveland/
│   │   ├── heart_disease.csv
│   │   └── prepared/
│   ├── hungarian/
│   │   ├── heart_disease.csv
│   │   └── prepared/
│   ├── switzerland/
│   │   ├── heart_disease.csv
│   │   └── prepared/
│   ├── va/
│   │   ├── heart_disease.csv
│   │   └── prepared/
│   ├── federated_client.py
│   └── train_local.py
│
├── dataset/
│   └── Fichiers sources UCI Heart Disease
│
├── evaluation/
│   ├── evaluate_global.py
│   ├── evaluate_optimized_threshold.py
│   ├── test_global_model.py
│   ├── test_model.py
│   └── predict_patient.py
│
├── interface/
│   ├── assets/
│   │   └── style.css
│   ├── app.py
│   ├── dashboard.py
│   ├── prediction.py
│   ├── federated.py
│   ├── performance.py
│   ├── about.py
│   └── utils.py
│
├── model/
│   └── autoencoder.py
│
├── models/
│   ├── global_autoencoder.pth
│   └── global_round_*.pth
│
├── preprocessing/
│   ├── prepare_data.py
│   ├── prepare_clients.py
│   └── verify_prepared.py
│
├── results/
│   ├── global_evaluation.csv
│   ├── global_summary.csv
│   ├── optimized_evaluation.csv
│   └── docker_experiments/
│
├── server/
│   └── server.py
│
├── tests/
│   └── test_prediction.py
│
├── .streamlit/
│   └── config.toml
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-lock-docker.txt
└── README.md
```

Les dossiers `prepared/` contiennent les fichiers nécessaires à l'entraînement et à l'évaluation des différents clients.

# 14. Installation locale

## 14.1. Prérequis

- Python 3.12.
- Git.
- PowerShell sous Windows ou un terminal Linux/macOS.

## 14.2. Cloner le dépôt

```powershell
git clone https://github.com/KaoutarSabry/Federated-Heart-Disease-Detection.git
cd Federated-Heart-Disease-Detection
```

## 14.3. Créer un environnement virtuel

```powershell
python -m venv venv
```

## 14.4. Activer l'environnement

Sous Windows :

```powershell
.\venv\Scripts\Activate.ps1
```

Sous Linux/macOS :

```bash
source venv/bin/activate
```

## 14.5. Installer les dépendances

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 14.6. Vérifier l'installation

```powershell
python -c "import torch, flwr, streamlit, pandas, sklearn; print('Installation reussie')"
```

# 15. Lancement de l'interface Streamlit

Si le modèle global, les préprocesseurs et les résultats sont déjà disponibles dans le dépôt, il n'est pas nécessaire de refaire l'entraînement.

Depuis la racine du projet :

```powershell
python -m streamlit run interface/app.py
```

Ouvrir ensuite :

http://localhost:8501

Pour arrêter l'application, utiliser :

```text
Ctrl + C
```

# 16. Reproduction de l'apprentissage fédéré

Cette étape permet de reproduire l'entraînement depuis les sources.

## Étape 1 — Préparer les données

```powershell
python -m preprocessing.prepare_data
python -m preprocessing.prepare_clients
python -m preprocessing.verify_prepared
```

## Étape 2 — Démarrer le serveur

Dans un premier terminal :

```powershell
python -m server.server
```

Le serveur écoute sur :

```text
127.0.0.1:8080
```

## Étape 3 — Démarrer les clients

Ouvrir quatre terminaux supplémentaires et activer l'environnement virtuel dans chacun.

Terminal 2 :

```powershell
python -m clients.federated_client cleveland
```

Terminal 3 :

```powershell
python -m clients.federated_client hungarian
```

Terminal 4 :

```powershell
python -m clients.federated_client switzerland
```

Terminal 5 :

```powershell
python -m clients.federated_client va
```

À la fin de l'entraînement, le modèle global est sauvegardé dans :

```text
models/global_autoencoder.pth
```

# 17. Évaluation et tests

## Optimiser le seuil et évaluer les performances

```powershell
python -m evaluation.evaluate_optimized_threshold
```

## Effectuer une évaluation globale

```powershell
python -m evaluation.evaluate_global
```

## Tests complémentaires

```powershell
python -m evaluation.test_global_model
python -m evaluation.test_model
```

## Prédiction en ligne de commande

```powershell
python -m evaluation.predict_patient
```

Cette commande nécessite 26 valeurs déjà prétraitées.

L'interface Streamlit permet, quant à elle, de saisir directement les 13 caractéristiques originales.

## Tests automatisés

Si pytest est installé :

```powershell
python -m pytest tests/ -v
```

Après un nouvel entraînement, il est nécessaire de réévaluer le seuil de détection correspondant au nouveau modèle.

# 18. Exécution avec Docker Compose

## 18.1. Prérequis

- Docker Desktop installé et démarré.
- Docker Compose v2.

## 18.2. Étape 1 — Cloner le dépôt

```powershell
git clone https://github.com/KaoutarSabry/Federated-Heart-Disease-Detection.git
cd Federated-Heart-Disease-Detection
```

## 18.3. Étape 2 — Construire l'image

```powershell
docker compose build
```

## 18.4. Étape 3 — Lancer uniquement l'interface

```powershell
docker compose up --build -d interface
```

Accéder à :

http://localhost:8501

## 18.5. Étape 4 — Lancer l'ensemble fédéré

```powershell
docker compose --profile training up --build
```

Cette commande démarre :

- Le serveur Flower.
- Les quatre clients fédérés.
- L'interface Streamlit.

Les clients attendent que le serveur soit opérationnel avant de commencer leur exécution.

## 18.6. Étape 5 — Vérifier les conteneurs

```powershell
docker compose ps
```

## 18.7. Étape 6 — Consulter les journaux

Pour tous les services :

```powershell
docker compose logs -f
```

Pour un service particulier :

```powershell
docker compose logs -f server
docker compose logs -f client-cleveland
docker compose logs -f client-hungarian
docker compose logs -f client-switzerland
docker compose logs -f client-va
```

## 18.8. Étape 7 — Arrêter les services

```powershell
docker compose down
```

# 19. Persistance des modèles et des résultats

Le fichier `docker-compose.yml` configure un volume pour le serveur :

```yaml
volumes:
  - ./docker-output/models:/app/models
```

Les modèles enregistrés par le serveur dans `/app/models` sont ainsi conservés sur la machine hôte dans :

```text
docker-output/models/
```

Ce volume permet de conserver les fichiers après l'arrêt ou la suppression du conteneur.

**Important :** ce volume est monté uniquement dans le service serveur. Il n'est pas partagé automatiquement avec le service Streamlit. Un modèle nouvellement entraîné dans Docker ne remplace donc pas automatiquement celui chargé par l'interface.

De même, les résultats produits par une commande d'évaluation exécutée dans un conteneur temporaire ne sont pas automatiquement enregistrés dans le dossier `results/` de l'hôte.

Pour récupérer les résultats depuis un conteneur serveur déjà démarré, utiliser par exemple :

```powershell
docker cp cardiofed-server:/app/results/global_evaluation.csv .\results\global_evaluation.csv

docker cp cardiofed-server:/app/results/global_summary.csv .\results\global_summary.csv
```

# 20. Limites et perspectives

## 20.1. Limites méthodologiques

- L'imputation initiale est effectuée avant la séparation des données, ce qui présente un risque de fuite d'information.
- La normalisation commune est calculée à partir des données d'entraînement des quatre clients réunies.
- Le système ne garantit pas une confidentialité complète de bout en bout.
- Les distributions des classes diffèrent entre les clients.
- Le modèle présente un nombre important de faux positifs.
- Les résultats dépendent des jeux de données et des configurations expérimentales.

## 20.2. Limites techniques

- Les coûts de communication présentés sont théoriques.
- Le modèle global sauvegardé par Docker n'est pas automatiquement synchronisé avec l'interface.
- Les expériences de tolérance aux pannes ne garantissent pas une disponibilité en production.
- Le système utilise une image Docker basée sur Python CPU.

## 20.3. Perspectives d'amélioration

- Améliorer le prétraitement.
- Réduire les risques de fuite d'information.
- Étudier une normalisation locale ou fédérée.
- Optimiser les performances de détection.
- Réduire les faux positifs.
- Comparer différentes stratégies d'agrégation.
- Étudier la tolérance aux pannes.
- Mesurer expérimentalement les coûts de communication.
- Renforcer la confidentialité.
- Améliorer la synchronisation du modèle global et de l'interface.

# 21. Équipe et contributions

Projet réalisé dans le cadre du Master d'Excellence ADIA.

| Membre             | Contributions                                                                                                                                                                 |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Douaa En-nahli** | Préparation et prétraitement des données, développement de l'autoencodeur PyTorch, apprentissage fédéré avec Flower et FedAvg, évaluation du modèle et optimisation du seuil. |
| **Kaoutar Sabry**  | Développement de l'interface Streamlit, intégration du modèle global, visualisations interactives, mise en place et intégration du déploiement Docker et Docker Compose.      |

# 22. Avertissement

CardioFed AI est un prototype universitaire expérimental destiné à l'étude de l'apprentissage automatique, de l'apprentissage fédéré et des systèmes distribués.

Il ne constitue pas un dispositif médical et ne doit pas être utilisé pour établir un diagnostic ou prendre une décision thérapeutique.

---

**CardioFed AI — Master d'Excellence ADIA**  
**Module : Systèmes distribués — Année universitaire 2026**

Dépôt GitHub : https://github.com/KaoutarSabry/Federated-Heart-Disease-Detection
