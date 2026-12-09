# CardioFed AI â€” DÃ©tection des anomalies cardiaques par apprentissage fÃ©dÃ©rÃ©

**Projet universitaire â€” Master d'Excellence ADIA**
**Module : SystÃ¨mes distribuÃ©s â€” AnnÃ©e universitaire 2026**

CardioFed AI est une application expÃ©rimentale de dÃ©tection des anomalies cardiaques reposant sur l'apprentissage fÃ©dÃ©rÃ© (*Federated Learning*). Le projet combine PyTorch, Flower, Streamlit et Docker afin de concevoir, entraÃ®ner, Ã©valuer et dÃ©ployer un modÃ¨le global Ã  partir de quatre clients distribuÃ©s.

---

## Sommaire

1. PrÃ©sentation du projet
2. Objectifs
3. Technologies utilisÃ©es
4. Jeux de donnÃ©es
5. PrÃ©paration et prÃ©traitement
6. Architecture du systÃ¨me
7. ModÃ¨le de dÃ©tection
8. Apprentissage fÃ©dÃ©rÃ©
9. Interface utilisateur
10. RÃ©sultats expÃ©rimentaux
11. CoÃ»ts de communication
12. DÃ©ploiement Docker
13. Structure du projet
14. Installation locale
15. Lancement de Streamlit
16. Reproduction de l'apprentissage fÃ©dÃ©rÃ©
17. Ã‰valuation et tests
18. ExÃ©cution avec Docker Compose
19. Persistance des modÃ¨les et rÃ©sultats
20. Limites et perspectives
21. Ã‰quipe et contributions
22. Avertissement

---

## 1. PrÃ©sentation du projet

L'objectif de CardioFed AI est d'entraÃ®ner un modÃ¨le de dÃ©tection d'anomalies sur plusieurs clients distribuÃ©s sans transfÃ©rer leurs fichiers de donnÃ©es brutes au serveur central pendant l'entraÃ®nement fÃ©dÃ©rÃ©.

Le systÃ¨me repose sur quatre clients reprÃ©sentant quatre Ã©tablissements du jeu de donnÃ©es UCI Heart Disease.

Chaque client effectue un entraÃ®nement local. Le serveur central utilise la stratÃ©gie FedAvg pour agrÃ©ger les paramÃ¨tres des modÃ¨les locaux et construire un modÃ¨le global.

Ce modÃ¨le global est ensuite exploitÃ© par une application web interactive dÃ©veloppÃ©e avec Streamlit.

Le projet intÃ¨gre Ã©galement Docker et Docker Compose pour faciliter l'exÃ©cution des composants dans des conteneurs indÃ©pendants.

## 2. Objectifs

- Concevoir une architecture d'apprentissage distribuÃ©e.
- PrÃ©parer et rÃ©partir les donnÃ©es entre quatre clients.
- DÃ©velopper un autoencodeur avec PyTorch.
- Mettre en place un apprentissage fÃ©dÃ©rÃ© avec Flower.
- AgrÃ©ger les paramÃ¨tres locaux avec FedAvg.
- DÃ©tecter les observations potentiellement anormales.
- Optimiser le seuil de dÃ©tection.
- Ã‰valuer les performances individuelles et globales.
- Ã‰tudier les coÃ»ts de communication.
- DÃ©velopper une interface web avec Streamlit.
- Conteneuriser les composants avec Docker.
- Faciliter la reproductibilitÃ© des expÃ©riences.

## 3. Technologies utilisÃ©es

| Technologie | Utilisation |
|---|---|
| Python 3.12 | Langage principal |
| PyTorch | Construction et entraÃ®nement du modÃ¨le |
| Flower | Apprentissage fÃ©dÃ©rÃ© |
| Scikit-learn | PrÃ©traitement et Ã©valuation |
| NumPy | Calcul numÃ©rique |
| Pandas | Traitement des donnÃ©es |
| Joblib | Sauvegarde des prÃ©processeurs |
| Streamlit | Interface utilisateur |
| Plotly | Visualisations interactives |
| Graphviz | Diagrammes |
| Docker | Conteneurisation |
| Docker Compose | Orchestration des services |
| Git et GitHub | Gestion du code source |

Les dÃ©pendances principales sont dÃ©finies dans `requirements.txt`. Les versions utilisÃ©es pour l'environnement Docker sont verrouillÃ©es dans `requirements-lock-docker.txt`.

## 4. Jeux de donnÃ©es

Le projet utilise le jeu de donnÃ©es public UCI Heart Disease.

Source : https://archive.ics.uci.edu/dataset/45/heart+disease

Les donnÃ©es sont rÃ©parties entre quatre clients :

- Cleveland
- Hungarian
- Switzerland
- VA Long Beach

La variable cible est transformÃ©e en classification binaire :

- `0` : observation normale.
- `1` : observation anormale.

### RÃ©partition des donnÃ©es prÃ©parÃ©es

| Ensemble | Nombre d'Ã©chantillons |
|---|---:|
| EntraÃ®nement | 587 |
| Validation | 148 |
| Test | 185 |
| **Total** | **920** |

Chaque observation contient 26 valeurs :

- 13 caractÃ©ristiques mÃ©dicales prÃ©parÃ©es.
- 13 indicateurs de valeurs manquantes.

## 5. PrÃ©paration et prÃ©traitement

La prÃ©paration des donnÃ©es est organisÃ©e dans le dossier `preprocessing/`.

### `prepare_data.py`

Ce script assure :

- La lecture des fichiers sources du dossier `dataset/`.
- L'extraction des caractÃ©ristiques et de la cible.
- La transformation de la cible en deux classes.
- La gÃ©nÃ©ration des fichiers CSV pour les quatre clients.

Les fichiers sont enregistrÃ©s dans `clients/<client>/heart_disease.csv`.

### `prepare_clients.py`

Ce script rÃ©alise :

- Le nettoyage des donnÃ©es.
- Le traitement des valeurs manquantes.
- La prÃ©paration des caractÃ©ristiques.
- La normalisation.
- La crÃ©ation des indicateurs de valeurs manquantes.
- La division en ensembles d'entraÃ®nement, de validation et de test.
- La sauvegarde des donnÃ©es prÃ©parÃ©es.

Certaines valeurs Ã©gales Ã  zÃ©ro sont considÃ©rÃ©es comme manquantes :

- `chol` pour Switzerland et VA.
- `trestbps` pour VA.

Le prÃ©traitement produit 26 valeurs par observation.

La rÃ©partition utilisÃ©e est de 64 % pour l'entraÃ®nement, 16 % pour la validation et 20 % pour le test.

Les prÃ©processeurs sont sauvegardÃ©s dans `preprocessor.joblib` et les donnÃ©es numÃ©riques au format `.npy`.

### `verify_prepared.py`

Ce script permet de vÃ©rifier les donnÃ©es prÃ©parÃ©es avant leur utilisation par les clients.

**Point mÃ©thodologique :** dans l'implÃ©mentation actuelle, la normalisation est calculÃ©e Ã  partir des donnÃ©es d'entraÃ®nement des quatre clients rÃ©unies. Le prÃ©traitement utilise donc des donnÃ©es regroupÃ©es avant la phase fÃ©dÃ©rÃ©e. Le systÃ¨me ne garantit pas une confidentialitÃ© complÃ¨te de bout en bout.

## 6. Architecture du systÃ¨me

Le systÃ¨me comprend quatre clients fÃ©dÃ©rÃ©s, un serveur central Flower et une interface Streamlit.

```mermaid
flowchart TB
    subgraph Clients["QUATRE CLIENTS"]
        C1["Cleveland"]
        C2["Hungarian"]
        C3["Switzerland"]
        C4["VA"]
    end

    subgraph FL["APPRENTISSAGE FÃ‰DÃ‰RÃ‰"]
        S["Serveur Flower"]
        F["AgrÃ©gation FedAvg"]
        M["ModÃ¨le global"]
        S --> F --> M
    end

    C1 <--> S
    C2 <--> S
    C3 <--> S
    C4 <--> S

    M --> I["Interface Streamlit"]
    I --> P["PrÃ©diction"]
    I --> D["Tableau de bord"]
    I --> E["Ã‰valuation"]
```

### Configuration

| ParamÃ¨tre | Valeur |
|---|---|
| Nombre de clients | 4 |
| StratÃ©gie | FedAvg |
| Rounds configurÃ©s | 20 |
| Epochs locales par round | 2 |
| Batch size | 16 |
| Learning rate | 0.0005 |
| Dimension d'entrÃ©e | 26 |
| Dimension latente | 8 |
| Communication | Flower / gRPC |

## 7. ModÃ¨le de dÃ©tection

Le modÃ¨le est un autoencodeur dÃ©veloppÃ© avec PyTorch dans `model/autoencoder.py`.

### Architecture

```text
EntrÃ©e       Encodeur       Latent       DÃ©codeur       Sortie

  26    -->     16     -->     8     -->     16    -->     26
```

Le modÃ¨le comporte 1 154 paramÃ¨tres.

### Principe de fonctionnement

L'autoencodeur est entraÃ®nÃ© uniquement sur les observations normales.

Il apprend Ã  reconstruire les observations reÃ§ues. L'Ã©cart entre les valeurs initiales et les valeurs reconstruites est calculÃ© avec la fonction Mean Squared Error (MSE).

L'erreur de reconstruction reprÃ©sente le score d'anomalie.

### Seuil de dÃ©tection

Le seuil obtenu lors de l'expÃ©rience documentÃ©e est :

`0.257748007774353`

La dÃ©cision est prise selon la rÃ¨gle suivante :

| Condition | DÃ©cision |
|---|---|
| Erreur â‰¤ seuil | Aucune anomalie dÃ©tectÃ©e |
| Erreur > seuil | Anomalie dÃ©tectÃ©e |

## 8. Apprentissage fÃ©dÃ©rÃ© avec Flower

L'apprentissage fÃ©dÃ©rÃ© est organisÃ© autour de deux fichiers principaux :

- `server/server.py`
- `clients/federated_client.py`

### Fonctionnement

1. Le serveur initialise le modÃ¨le global.
2. Les quatre clients se connectent au serveur.
3. Le serveur distribue les paramÃ¨tres globaux.
4. Chaque client entraÃ®ne localement son modÃ¨le.
5. Les clients transmettent les paramÃ¨tres actualisÃ©s.
6. Le serveur agrÃ¨ge les paramÃ¨tres avec FedAvg.
7. Le modÃ¨le global est redistribuÃ© aux clients.
8. Le processus se rÃ©pÃ¨te pendant les rounds configurÃ©s.

Les fichiers contenant les donnÃ©es brutes ne sont pas transmis au serveur pendant l'entraÃ®nement.

### Fichiers principaux

| Fichier | Fonction |
|---|---|
| `server/server.py` | Coordination et agrÃ©gation |
| `clients/federated_client.py` | EntraÃ®nement local fÃ©dÃ©rÃ© |
| `clients/train_local.py` | EntraÃ®nement local classique |
| `model/autoencoder.py` | Architecture du modÃ¨le |

Le modÃ¨le global est sauvegardÃ© dans :

`models/global_autoencoder.pth`

Des checkpoints intermÃ©diaires sont Ã©galement disponibles dans le dossier `models/`.

## 9. Interface utilisateur Streamlit

L'application est dÃ©veloppÃ©e dans le dossier `interface/`.

Le fichier principal est `interface/app.py`.

Elle comporte cinq pages :

| Page | FonctionnalitÃ©s |
|---|---|
| Vue gÃ©nÃ©rale | Tableau de bord et statistiques |
| PrÃ©diction | Saisie des 13 caractÃ©ristiques et dÃ©tection |
| Apprentissage fÃ©dÃ©rÃ© | Architecture, clients et coÃ»ts de communication |
| Performances | MÃ©triques, graphiques et matrices de confusion |
| Ã€ propos | PrÃ©sentation du projet et informations techniques |

### Fonctionnement de la prÃ©diction

L'utilisateur saisit les 13 caractÃ©ristiques mÃ©dicales originales.

L'application applique le prÃ©traitement, construit les 26 valeurs attendues par le modÃ¨le, calcule l'erreur de reconstruction et la compare au seuil de dÃ©tection.

Le rÃ©sultat affiche :

- L'erreur de reconstruction.
- Le seuil utilisÃ©.
- La dÃ©cision du modÃ¨le.
- Une visualisation interactive.
- Les informations techniques du prÃ©traitement.

## 10. RÃ©sultats expÃ©rimentaux

Les rÃ©sultats suivants sont obtenus sur les ensembles de test avec un seuil optimisÃ© Ã  partir des donnÃ©es de validation.

### RÃ©sultats par client

| Centre | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Cleveland | 50.82 % | 48.28 % | 100.00 % | 65.12 % |
| Hungarian | 77.97 % | 65.38 % | 80.95 % | 72.34 % |
| Switzerland | 92.00 % | 92.00 % | 100.00 % | 95.83 % |
| VA | 75.00 % | 77.78 % | 93.33 % | 84.85 % |
| **Global** | **70.27 %** | **66.21 %** | **94.12 %** | **77.73 %** |

### MÃ©triques globales complÃ©mentaires

| MÃ©trique | RÃ©sultat |
|---|---:|
| Accuracy | 70.27 % |
| Precision | 66.21 % |
| Recall | 94.12 % |
| F1-score | 77.73 % |
| F2-score | 86.80 % |
| ROC-AUC | 75.89 % |
| PR-AUC | 75.93 % |

### Matrice de confusion globale

| Classe rÃ©elle / prÃ©dite | Normale | Anormale |
|---|---:|---:|
| Normale | 34 | 49 |
| Anormale | 6 | 96 |

Le modÃ¨le prÃ©sente un rappel Ã©levÃ©, mais gÃ©nÃ¨re Ã©galement un nombre important de faux positifs.

La spÃ©cificitÃ© globale est de 40.96 %.

Ces rÃ©sultats montrent que le modÃ¨le dÃ©tecte une grande partie des observations anormales, mais qu'il prÃ©sente encore des difficultÃ©s pour identifier correctement certaines observations normales.

### RÃ©sultats enregistrÃ©s

```text
results/
â”œâ”€â”€ global_evaluation.csv
â”œâ”€â”€ global_summary.csv
â”œâ”€â”€ optimized_evaluation.csv
â””â”€â”€ docker_experiments/
    â”œâ”€â”€ experiments_summary.csv
    â”œâ”€â”€ failure_recovery.csv
    â””â”€â”€ model_evaluation.csv
```

## 11. CoÃ»ts de communication

Le modÃ¨le contient 1 154 paramÃ¨tres, reprÃ©sentant environ 4.51 Kio en Float32.

Pour quatre clients et vingt rounds :

| Indicateur | Valeur |
|---|---:|
| ParamÃ¨tres du modÃ¨le | 1 154 |
| Taille des paramÃ¨tres | 4.51 Kio |
| Volume thÃ©orique par round | 36.06 Kio |
| Volume total thÃ©orique | 721.25 Kio |
| Nombre d'Ã©changes de modÃ¨les | 160 |

Ces valeurs sont des estimations thÃ©oriques et ne comprennent pas les surcoÃ»ts rÃ©seau, la sÃ©rialisation et les messages de contrÃ´le.

## 12. DÃ©ploiement Docker

Le projet utilise Docker et Docker Compose pour exÃ©cuter les composants dans des conteneurs indÃ©pendants.

### Fichiers Docker

| Fichier | Fonction |
|---|---|
| `Dockerfile` | Construction de l'image de l'application |
| `docker-compose.yml` | Orchestration des services |
| `.dockerignore` | Exclusion des fichiers inutiles du contexte de construction |
| `requirements-lock-docker.txt` | DÃ©pendances Docker verrouillÃ©es |

### Image Docker

L'image utilise :

`python:3.12-slim`

Le Dockerfile :

1. Configure l'environnement Python.
2. Installe `libgomp1`.
3. Installe PyTorch CPU depuis son index officiel.
4. Installe les autres dÃ©pendances verrouillÃ©es depuis PyPI.
5. VÃ©rifie les dÃ©pendances avec `pip check`.
6. Copie les fichiers du projet.
7. Configure le dÃ©marrage de Streamlit.

### Services Docker Compose

| Service | RÃ´le |
|---|---|
| `interface` | Application Streamlit |
| `server` | Serveur Flower |
| `client-cleveland` | Client Cleveland |
| `client-hungarian` | Client Hungarian |
| `client-switzerland` | Client Switzerland |
| `client-va` | Client VA |

### Communication

Les services communiquent sur le rÃ©seau Docker :

`cardiofed-network`

Le serveur Flower Ã©coute sur le port 8080.

Les clients utilisent l'adresse :

`server:8080`

Les clients attendent que le serveur soit opÃ©rationnel avant de commencer leur exÃ©cution, grÃ¢ce au mÃ©canisme `healthcheck` et Ã  `depends_on`.

### Profils Docker

Deux modes sont prÃ©vus :

**Mode interface :** exÃ©cution de Streamlit seul.

**Mode training :** exÃ©cution du serveur Flower et des quatre clients, avec l'interface.

Les variables d'environnement utilisÃ©es comprennent :

| Variable | Fonction | Valeur par dÃ©faut |
|---|---|---|
| `FLOWER_SERVER_ADDRESS` | Adresse du serveur Flower | DÃ©finie par service |
| `NUM_ROUNDS` | Nombre de rounds | 20 |
| `TRAINING_DELAY` | DÃ©lai configurable pour les tests de panne | 0 |

## 13. Structure du projet

```text
Federated-Heart-Disease-Detection/
â”‚
â”œâ”€â”€ clients/
â”‚   â”œâ”€â”€ cleveland/
â”‚   â”‚   â”œâ”€â”€ heart_disease.csv
â”‚   â”‚   â””â”€â”€ prepared/
â”‚   â”œâ”€â”€ hungarian/
â”‚   â”‚   â”œâ”€â”€ heart_disease.csv
â”‚   â”‚   â””â”€â”€ prepared/
â”‚   â”œâ”€â”€ switzerland/
â”‚   â”‚   â”œâ”€â”€ heart_disease.csv
â”‚   â”‚   â””â”€â”€ prepared/
â”‚   â”œâ”€â”€ va/
â”‚   â”‚   â”œâ”€â”€ heart_disease.csv
â”‚   â”‚   â””â”€â”€ prepared/
â”‚   â”œâ”€â”€ federated_client.py
â”‚   â””â”€â”€ train_local.py
â”‚
â”œâ”€â”€ dataset/
â”‚
â”œâ”€â”€ evaluation/
â”‚   â”œâ”€â”€ evaluate_global.py
â”‚   â”œâ”€â”€ evaluate_optimized_threshold.py
â”‚   â”œâ”€â”€ test_global_model.py
â”‚   â”œâ”€â”€ test_model.py
â”‚   â””â”€â”€ predict_patient.py
â”‚
â”œâ”€â”€ interface/
â”‚   â”œâ”€â”€ assets/
â”‚   â”‚   â””â”€â”€ style.css
â”‚   â”œâ”€â”€ app.py
â”‚   â”œâ”€â”€ dashboard.py
â”‚   â”œâ”€â”€ prediction.py
â”‚   â”œâ”€â”€ federated.py
â”‚   â”œâ”€â”€ performance.py
â”‚   â”œâ”€â”€ about.py
â”‚   â””â”€â”€ utils.py
â”‚
â”œâ”€â”€ model/
â”‚   â””â”€â”€ autoencoder.py
â”‚
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ global_autoencoder.pth
â”‚   â””â”€â”€ global_round_*.pth
â”‚
â”œâ”€â”€ preprocessing/
â”‚   â”œâ”€â”€ prepare_data.py
â”‚   â”œâ”€â”€ prepare_clients.py
â”‚   â””â”€â”€ verify_prepared.py
â”‚
â”œâ”€â”€ results/
â”‚   â”œâ”€â”€ global_evaluation.csv
â”‚   â”œâ”€â”€ global_summary.csv
â”‚   â”œâ”€â”€ optimized_evaluation.csv
â”‚   â””â”€â”€ docker_experiments/
â”‚
â”œâ”€â”€ server/
â”‚   â””â”€â”€ server.py
â”‚
â”œâ”€â”€ tests/
â”‚   â””â”€â”€ test_prediction.py
â”‚
â”œâ”€â”€ .streamlit/
â”‚   â””â”€â”€ config.toml
â”‚
â”œâ”€â”€ .dockerignore
â”œâ”€â”€ .gitignore
â”œâ”€â”€ Dockerfile
â”œâ”€â”€ docker-compose.yml
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ requirements-lock-docker.txt
â””â”€â”€ README.md
```

## 14. Installation locale

### PrÃ©requis

- Python 3.12.
- Git.
- PowerShell sous Windows ou un terminal Linux/macOS.

### Cloner le dÃ©pÃ´t

```powershell
git clone https://github.com/KaoutarSabry/Federated-Heart-Disease-Detection.git
cd Federated-Heart-Disease-Detection
```

### CrÃ©er un environnement virtuel

```powershell
python -m venv venv
```

### Activer l'environnement

```powershell
.\venv\Scripts\Activate.ps1
```

Sous Linux/macOS :

```bash
source venv/bin/activate
```

### Installer les dÃ©pendances

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### VÃ©rifier l'installation

```powershell
python -c "import torch, flwr, streamlit, pandas, sklearn; print('Installation rÃ©ussie')"
```

## 15. Lancement de Streamlit

Si le modÃ¨le global, les prÃ©processeurs et les rÃ©sultats sont dÃ©jÃ  disponibles, il n'est pas nÃ©cessaire de refaire l'entraÃ®nement.

Depuis la racine du projet :

```powershell
python -m streamlit run interface/app.py
```

Ouvrir ensuite :

http://localhost:8501

Pour arrÃªter l'application, utiliser `Ctrl + C`.

## 16. Reproduction de l'apprentissage fÃ©dÃ©rÃ©

Cette Ã©tape permet de reproduire l'entraÃ®nement depuis les sources.

### Ã‰tape 1 â€” PrÃ©parer les donnÃ©es

```powershell
python -m preprocessing.prepare_data
python -m preprocessing.prepare_clients
python -m preprocessing.verify_prepared
```

### Ã‰tape 2 â€” DÃ©marrer le serveur

Dans un premier terminal :

```powershell
python -m server.server
```

Le serveur Ã©coute sur `127.0.0.1:8080`.

### Ã‰tape 3 â€” DÃ©marrer les clients

Ouvrir quatre terminaux supplÃ©mentaires et activer l'environnement virtuel dans chacun.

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

Ã€ la fin de l'entraÃ®nement, le modÃ¨le global est sauvegardÃ© dans `models/global_autoencoder.pth`.

## 17. Ã‰valuation et tests

### Optimiser le seuil et Ã©valuer les performances

```powershell
python -m evaluation.evaluate_optimized_threshold
```

### Effectuer une Ã©valuation globale

```powershell
python -m evaluation.evaluate_global
```

### Tests complÃ©mentaires

```powershell
python -m evaluation.test_global_model
python -m evaluation.test_model
```

### PrÃ©diction en ligne de commande

```powershell
python -m evaluation.predict_patient
```

Cette commande nÃ©cessite 26 valeurs dÃ©jÃ  prÃ©traitÃ©es.

### Tests automatisÃ©s

Si pytest est installÃ© :

```powershell
python -m pytest tests/ -v
```

AprÃ¨s un nouvel entraÃ®nement, il est nÃ©cessaire de rÃ©Ã©valuer le seuil de dÃ©tection correspondant au nouveau modÃ¨le.

## 18. ExÃ©cution avec Docker Compose

### PrÃ©requis

- Docker Desktop installÃ© et dÃ©marrÃ©.
- Docker Compose v2.

### Ã‰tape 1 â€” Cloner le dÃ©pÃ´t

```powershell
git clone https://github.com/KaoutarSabry/Federated-Heart-Disease-Detection.git
cd Federated-Heart-Disease-Detection
```

### Ã‰tape 2 â€” Construire l'image

```powershell
docker compose build
```

### Ã‰tape 3 â€” Lancer uniquement l'interface

```powershell
docker compose up --build -d interface
```

AccÃ©der Ã  :

http://localhost:8501

### Ã‰tape 4 â€” Lancer l'ensemble fÃ©dÃ©rÃ©

```powershell
docker compose --profile training up --build
```

Cette commande dÃ©marre :

- Le serveur Flower.
- Les quatre clients fÃ©dÃ©rÃ©s.
- L'interface Streamlit.

### Ã‰tape 5 â€” VÃ©rifier les conteneurs

```powershell
docker compose ps
```

### Ã‰tape 6 â€” Consulter les journaux

```powershell
docker compose logs -f
```

Pour un service particulier :

```powershell
docker compose logs -f server
```

```powershell
docker compose logs -f client-cleveland
```

### Ã‰tape 7 â€” ArrÃªter les services

```powershell
docker compose down
```

## 19. Persistance des modÃ¨les et rÃ©sultats

Le fichier `docker-compose.yml` configure le volume suivant pour le serveur :

```yaml
volumes:
  - ./docker-output/models:/app/models
```

Les modÃ¨les enregistrÃ©s par le serveur dans `/app/models` sont ainsi conservÃ©s sur la machine hÃ´te dans :

```text
docker-output/models/
```

Ce volume permet de conserver les fichiers aprÃ¨s l'arrÃªt ou la suppression du conteneur.

**Important :** ce volume est montÃ© uniquement dans le service serveur. Il n'est pas partagÃ© automatiquement avec le service Streamlit. Un modÃ¨le nouvellement entraÃ®nÃ© dans Docker ne remplace donc pas automatiquement celui chargÃ© par l'interface.

De mÃªme, les rÃ©sultats produits par une commande d'Ã©valuation exÃ©cutÃ©e dans un conteneur temporaire ne sont pas automatiquement enregistrÃ©s dans le dossier `results/` de l'hÃ´te.

Pour rÃ©cupÃ©rer les rÃ©sultats depuis un conteneur serveur dÃ©jÃ  dÃ©marrÃ©, utiliser par exemple :

```powershell
docker cp cardiofed-server:/app/results/global_evaluation.csv .\results\global_evaluation.csv
```

```powershell
docker cp cardiofed-server:/app/results/global_summary.csv .\results\global_summary.csv
```

## 20. Limites et perspectives

### Limites mÃ©thodologiques

- L'imputation initiale est effectuÃ©e avant la sÃ©paration des donnÃ©es, ce qui prÃ©sente un risque de fuite d'information.
- La normalisation commune est calculÃ©e Ã  partir des donnÃ©es d'entraÃ®nement des quatre clients rÃ©unies.
- Le systÃ¨me ne garantit pas une confidentialitÃ© complÃ¨te de bout en bout.
- Les distributions des classes diffÃ¨rent entre les clients.
- Le modÃ¨le prÃ©sente un nombre important de faux positifs.
- Les rÃ©sultats dÃ©pendent des jeux de donnÃ©es et des configurations expÃ©rimentales.

### Limites techniques

- Les coÃ»ts de communication prÃ©sentÃ©s sont thÃ©oriques.
- Le modÃ¨le global sauvegardÃ© par Docker n'est pas automatiquement synchronisÃ© avec l'interface.
- Les expÃ©riences de tolÃ©rance aux pannes ne garantissent pas une disponibilitÃ© en production.
- Le systÃ¨me utilise une image Docker basÃ©e sur Python CPU.

### Perspectives

- AmÃ©liorer le prÃ©traitement.
- RÃ©duire les risques de fuite d'information.
- Ã‰tudier une normalisation locale ou fÃ©dÃ©rÃ©e.
- Optimiser les performances de dÃ©tection.
- RÃ©duire les faux positifs.
- Comparer diffÃ©rentes stratÃ©gies d'agrÃ©gation.
- Ã‰tudier la tolÃ©rance aux pannes.
- Mesurer expÃ©rimentalement les coÃ»ts de communication.
- Renforcer la confidentialitÃ©.
- AmÃ©liorer la synchronisation du modÃ¨le global et de l'interface.

## 21. Ã‰quipe et contributions

Projet rÃ©alisÃ© dans le cadre du Master d'Excellence ADIA.

| Membre | Contributions |
|---|---|
| Douaa En-nahli | PrÃ©paration et prÃ©traitement des donnÃ©es, dÃ©veloppement de l'autoencodeur PyTorch, apprentissage fÃ©dÃ©rÃ© avec Flower et FedAvg, Ã©valuation du modÃ¨le et optimisation du seuil. |
| Kaoutar Sabry | DÃ©veloppement de l'interface Streamlit, intÃ©gration du modÃ¨le global, visualisations interactives, mise en place et intÃ©gration du dÃ©ploiement Docker et Docker Compose. |

## 22. Avertissement

CardioFed AI est un prototype universitaire expÃ©rimental destinÃ© Ã  l'Ã©tude de l'apprentissage automatique, de l'apprentissage fÃ©dÃ©rÃ© et des systÃ¨mes distribuÃ©s.

Il ne constitue pas un dispositif mÃ©dical et ne doit pas Ãªtre utilisÃ© pour Ã©tablir un diagnostic ou prendre une dÃ©cision thÃ©rapeutique.

---

**CardioFed AI â€” Master d'Excellence ADIA**
**Module : SystÃ¨mes distribuÃ©s â€” 2026**

DÃ©pÃ´t GitHub : https://github.com/KaoutarSabry/Federated-Heart-Disease-Detection
