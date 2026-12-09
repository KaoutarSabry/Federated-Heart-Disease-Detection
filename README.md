
# CardioFed AI — Détection des anomalies cardiaques par apprentissage fédéré

## 1. Présentation du projet

CardioFed AI est une application expérimentale de détection des anomalies cardiaques basée sur l'apprentissage fédéré.

Ce projet est réalisé dans le cadre du module **Systèmes distribués** du **Master d'Excellence ADIA — Année universitaire 2026**.

L'objectif est d'entraîner un modèle de détection d'anomalies sur plusieurs clients distribués, sans transférer leurs données brutes pendant l'entraînement fédéré.

Le système utilise PyTorch pour l'apprentissage automatique, Flower pour l'apprentissage fédéré et Streamlit pour l'interface utilisateur.

## 2. Objectifs

- Concevoir une architecture d'apprentissage distribuée.
- Entraîner un autoencodeur sur plusieurs clients.
- Agréger les paramètres locaux avec FedAvg.
- Détecter les anomalies cardiaques.
- Évaluer les performances du modèle global.
- Étudier les coûts de communication.
- Proposer une interface web interactive de démonstration.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| PyTorch | Construction et entraînement du modèle |
| Flower | Apprentissage fédéré |
| Scikit-learn | Prétraitement et évaluation |
| NumPy et Pandas | Traitement des données |
| Joblib | Sauvegarde des préprocesseurs |
| Streamlit | Interface utilisateur |
| Plotly | Visualisations interactives |
| Graphviz | Diagrammes d'architecture |
| Git et GitHub | Versionnement et collaboration |

## 4. Jeux de données

Le projet utilise les données publiques UCI Heart Disease, réparties entre quatre clients :

- Cleveland
- Hungarian
- Switzerland
- VA Long Beach

Les classes sont représentées de manière binaire :

- 0 : classe normale.
- 1 : classe anormale.

Les données préparées sont réparties comme suit :

| Ensemble | Nombre d'échantillons |
|---|---:|
| Entraînement | 587 |
| Validation | 148 |
| Test | 185 |
| Total | 920 |

Chaque observation est représentée par 26 valeurs :

- 13 caractéristiques médicales normalisées.
- 13 indicateurs de valeurs manquantes.

Source : [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

## 5. Architecture du système

Le système repose sur quatre clients fédérés et un serveur central Flower.

Chaque client possède ses propres données et participe à l'entraînement local du modèle.

```mermaid
flowchart TB
    S["Serveur Flower - FedAvg"]

    C1["Client Cleveland"]
    C2["Client Hungarian"]
    C3["Client Switzerland"]
    C4["Client VA"]

    S <--> C1
    S <--> C2
    S <--> C3
    S <--> C4

    S --> M["Modèle global PyTorch"]
    M --> I["Interface Streamlit"]
    P["Préprocesseurs sauvegardés"] --> I
    R["Résultats expérimentaux"] --> I
```

### Configuration de l'apprentissage fédéré

- Nombre de clients : 4.
- Stratégie d'agrégation : FedAvg.
- Nombre de rounds configurés : 20.
- Nombre d'epochs locales par round : 2.
- Modèle : Autoencoder.
- Communication entre les clients et le serveur : Flower / gRPC.

## 6. Modèle de détection d'anomalies

Le modèle utilisé est un autoencodeur PyTorch entraîné uniquement sur les observations normales.

Son architecture est la suivante :

```text
Entrée       Encodeur       Latent       Décodeur       Sortie
  26    -->     16     -->     8     -->     16    -->     26
```

L'autoencodeur reconstruit les données reçues et calcule une erreur de reconstruction (MSE).

Le seuil de détection obtenu lors de l'évaluation est :

```text
0.257748007774353
```

La décision est effectuée selon les règles suivantes :

- Erreur inférieure ou égale au seuil : aucune anomalie détectée.
- Erreur supérieure au seuil : anomalie détectée.

## 7. Interface utilisateur

L'application web CardioFed AI est développée avec Streamlit.

Elle comporte cinq pages principales :

| Page | Fonctionnalités |
|---|---|
| Vue générale | Tableau de bord et statistiques globales |
| Prédiction | Saisie des 13 caractéristiques et détection des anomalies |
| Apprentissage fédéré | Architecture, clients, répartition des données et estimation des coûts de communication |
| Performances | Métriques, graphiques, matrices de confusion et export CSV |
| À propos | Présentation du projet, technologies, équipe et limites |

L'interface charge directement le modèle global et les préprocesseurs sauvegardés.

Les caractéristiques saisies sont automatiquement transformées en 26 valeurs avant d'être transmises au modèle PyTorch.

Le résultat comprend :

- L'erreur de reconstruction.
- Le seuil de détection.
- La décision du modèle.
- Une jauge interactive.
- Les détails techniques du prétraitement.

## 8. Résultats expérimentaux

Les performances suivantes sont obtenues sur les ensembles de test avec le seuil optimisé sur les données de validation.

| Centre | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Cleveland | 50.82 % | 48.28 % | 100.00 % | 65.12 % |
| Hungarian | 77.97 % | 65.38 % | 80.95 % | 72.34 % |
| Switzerland | 92.00 % | 92.00 % | 100.00 % | 95.83 % |
| VA | 75.00 % | 77.78 % | 93.33 % | 84.85 % |
| Global | 70.27 % | 66.21 % | 94.12 % | 77.73 % |

### Matrice de confusion globale

| Classe réelle / prédite | Normale | Anormale |
|---|---:|---:|
| Normale | 34 | 49 |
| Anormale | 6 | 96 |

Le modèle présente un rappel élevé, mais une spécificité relativement faible de 40.96 %. Il génère donc un nombre important de faux positifs.

Les résultats détaillés sont disponibles dans le fichier :

```text
results/optimized_evaluation.csv
```

## 9. Coûts de communication

Le modèle global contient 1 154 paramètres, représentant environ 4.51 Kio en Float32.

Pour une configuration de quatre clients et vingt rounds :

| Indicateur | Valeur |
|---|---:|
| Paramètres du modèle | 1 154 |
| Taille des paramètres | 4.51 Kio |
| Volume théorique par round | 36.06 Kio |
| Volume total théorique | 721.25 Kio |
| Nombre d'échanges de modèles | 160 |

Ces valeurs représentent une estimation théorique des échanges de paramètres. Elles n'incluent pas les surcoûts réseau, la sérialisation ou les messages de contrôle.

L'interface permet de modifier le nombre de clients et de rounds afin d'observer l'évolution de ce coût théorique.

## 10. Structure du projet

```text
federated-heart-disease/
│
├── clients/
│   ├── cleveland/
│   ├── hungarian/
│   ├── switzerland/
│   ├── va/
│   ├── federated_client.py
│   └── train_local.py
│
├── dataset/
│
├── evaluation/
│   ├── evaluate_global.py
│   ├── evaluate_optimized_threshold.py
│   ├── test_global_model.py
│   ├── test_model.py
│   └── predict_patient.py
│
├── model/
│   └── autoencoder.py
│
├── models/
│   └── global_autoencoder.pth
│
├── preprocessing/
│   ├── prepare_data.py
│   ├── prepare_clients.py
│   └── verify_prepared.py
│
├── results/
│
├── server/
│   └── server.py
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
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 11. Installation

### Prérequis

- Python 3.12 (version utilisée pour le développement de l'interface).
- Git.
- Un terminal PowerShell sous Windows.

### Cloner le projet

```powershell
git clone https://github.com/Ennahlidouaa/federated-heart-disease.git
cd federated-heart-disease
```

### Créer un environnement virtuel

```powershell
python -m venv venv
```

### Activer l'environnement virtuel

```powershell
.\venv\Scripts\Activate.ps1
```

### Installer les dépendances

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Toutes les dépendances du projet sont regroupées dans le fichier `requirements.txt`.

Les versions ne sont pas toutes figées. Il est recommandé de documenter les versions utilisées pour reproduire les expériences.

## 12. Lancer l'application Streamlit

Si le modèle global, les préprocesseurs et les résultats sont déjà disponibles, il n'est pas nécessaire de refaire l'entraînement.

Depuis la racine du projet, exécuter :

```powershell
python -m streamlit run interface/app.py
```

Puis ouvrir dans le navigateur :

http://localhost:8501

Pour arrêter l'application, utiliser `Ctrl + C` dans le terminal.

## 13. Reproduire l'entraînement fédéré

Cette étape est facultative pour utiliser l'interface avec le modèle déjà entraîné.

### Préparer les données

```powershell
python -m preprocessing.prepare_data
python -m preprocessing.prepare_clients
```

### Démarrer le serveur Flower

Dans un premier terminal :

```powershell
python -m server.server
```

Le serveur écoute sur `127.0.0.1:8080`.

### Démarrer les quatre clients

Ouvrir quatre autres terminaux, activer l'environnement virtuel dans chacun, puis lancer un client par terminal.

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

Certains checkpoints intermédiaires présents dans le dépôt peuvent provenir d'expériences précédentes.

## 14. Évaluation et tests

Pour évaluer le modèle global :

```powershell
python -m evaluation.evaluate_optimized_threshold
python -m evaluation.test_global_model
python -m evaluation.test_model
```

Pour générer les bilans globaux :

```powershell
python -m evaluation.evaluate_global
```

Pour effectuer une prédiction en ligne de commande :

```powershell
python -m evaluation.predict_patient
```

Cette dernière commande nécessite 26 valeurs déjà prétraitées.

L'interface Streamlit permet, quant à elle, de saisir directement les 13 caractéristiques originales.

En cas de nouvel entraînement, il faut vérifier que le seuil utilisé pour la prédiction correspond au nouveau modèle et aux nouveaux résultats d'évaluation.

## 15. Limites du projet

- Le prétraitement initial effectue une imputation avant la séparation des données, ce qui présente un risque de fuite d'information.
- La normalisation commune est calculée à partir des données d'entraînement des quatre clients regroupées.
- Le système ne garantit pas une confidentialité complète de bout en bout.
- Les distributions des classes diffèrent entre les clients.
- Le modèle présente un taux de faux positifs relativement élevé.
- Les coûts de communication affichés sont des estimations théoriques.
- Le modèle n'a pas fait l'objet d'une validation clinique.

## 16. Perspectives d'amélioration

- Améliorer le pipeline de prétraitement.
- Optimiser les performances de détection.
- Mesurer expérimentalement les coûts de communication.
- Étudier la tolérance aux pannes des clients.
- Comparer différentes stratégies d'agrégation.
- Renforcer la confidentialité des échanges.

## 17. Équipe et contributions

Projet réalisé par une équipe de trois étudiants.

| Membre | Contribution |
|---|---|
| Membre 1 : Douaa En-nahli  | Prétraitement, modèle PyTorch et apprentissage fédéré |
| Membre 2 : Kaoutar Sabry  | Interface Streamlit, intégration du modèle et visualisation |
| Membre 3 : Aya Nil  | Déploiement, tests et expérimentation du système distribué |

## 18. Avertissement

CardioFed AI est un prototype universitaire expérimental destiné à l'étude des systèmes distribués et de l'apprentissage fédéré.

Il ne constitue pas un dispositif médical et ne doit pas être utilisé pour établir un diagnostic.

---

**CardioFed AI — Master d'Excellence ADIA**

Module : Systèmes distribués — 2026
