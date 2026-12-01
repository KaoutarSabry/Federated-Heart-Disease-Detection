Détection des maladies cardiaques par apprentissage fédéré

Ce projet expérimental utilise PyTorch et Flower pour repérer des anomalies
cardiaques sans centraliser les données des patients pendant l'entraînement. Il
s'appuie sur quatre jeux de données médicaux (Cleveland, Hungarian, Switzerland
et VA) et un modèle de type autoencodeur.


Comment ça fonctionne ?

1. Préparer les données (preprocessing/)

Les scripts de préparation transforment les données brutes en fichiers prêts
pour l'entraînement :

  - prepare_data.py lit les fichiers dans dataset/ et crée un CSV par client
    dans clients/<client>/heart_disease.csv. Les étiquettes sont simplifiées en
    binaire : 0 = normal, 1 = anomalie (dès que la valeur d'origine dépasse 0).
  - prepare_clients.py nettoie ces CSV, découpe chaque jeu de données (64 %
    entraînement, 16 % validation, 20 % test) et enregistre les fichiers .npy
    ainsi que le préprocesseur dans clients/<client>/prepared/.
  - Chaque observation contient 26 colonnes : 13 mesures normalisées et 13
    indicateurs signalant les valeurs manquantes.

Point de vigilance : dans prepare_clients.py, la normalisation est calculée sur
les données d'entraînement des quatre clients réunies. Cette étape utilise donc
des données regroupées avant la fédération : ce projet ne garantit pas à lui
seul une confidentialité totale de bout en bout.

2. Entraîner le modèle en fédéré (model/, server/, clients/)

  - Le principe du modèle : l'autoencodeur (model/autoencoder.py, architecture
    26 → 16 → 8 → 16 → 26) n'apprend qu'à reconstruire des cas normaux. S'il
    peine à reconstruire les données d'un patient (erreur élevée), cela peut
    indiquer une anomalie.
  - L'orchestration Flower : le serveur (server/server.py) coordonne 20 rounds
    d'entraînement avec la stratégie FedAvg.
  - Le travail des clients : à chaque round, chaque client
    (clients/federated_client.py) entraîne le modèle localement pendant 2 epochs
    sur ses propres cas normaux, puis renvoie ses poids au serveur.
  - Si les quatre clients répondent sans erreur, le serveur agrège les poids et
    sauvegarde le modèle global dans models/global_autoencoder.pth (le code
    actuel ne crée plus de sauvegardes intermédiaires global_round_*.pth).

3. Évaluer et tester (evaluation/)

  - evaluate_optimized_threshold.py cherche sur les données de validation le
    seuil qui maximise le score F1, puis teste le modèle et écrit
    results/optimized_evaluation.csv.
  - evaluate_global.py génère les bilans globaux dans results/.
  - test_global_model.py évalue le modèle avec un seuil fixe défini dans le
    script.
  - predict_patient.py propose une petite démo en ligne de commande. Attention :
    il demande 26 valeurs déjà nettoyées et normalisées, pas les mesures brutes
    d'un patient.

Organisation du projet

| Dossier / Fichier             | À quoi ça sert                                                                                             |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `model/autoencoder.py`        | Architecture du modèle PyTorch                                                                             |
| `server/server.py`            | Serveur Flower (agrégation et sauvegarde du modèle global)                                                 |
| `clients/federated_client.py` | Client Flower pour l'entraînement local                                                                    |
| `clients/train_local.py`      | Entraînement local classique, sans Flower (pour comparer)                                                  |
| `preprocessing/`              | Scripts de préparation (`prepare_data.py`, `prepare_clients.py`) et de vérification (`verify_prepared.py`) |
| `clients/<client>/`           | Données CSV et dossier `prepared/` (`.npy` + `preprocessor.joblib`) de chaque client                       |
| `dataset/`                    | Fichiers sources bruts (`processed.*.data`)                                                                |
| `models/`                     | Modèle global entraîné (`global_autoencoder.pth`) et éventuels anciens checkpoints                         |
| `evaluation/`                 | Scripts d'évaluation, de test et de démonstration                                                          |
| `results/`                    | Résultats CSV générés (`global_evaluation.csv`, `global_summary.csv`, `optimized_evaluation.csv`)          |

Installation et lancement (Windows)

1. Installer les dépendances

Depuis la racine du projet dans PowerShell (si le dossier venv/ déjà présent
fonctionne, activez-le directement sans le recréer) :

py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

2. Préparer les données (facultatif si les dossiers prepared/ existent déjà)

python -m preprocessing.prepare_data
python -m preprocessing.prepare_clients

3. Lancer l'entraînement fédéré

Ouvrez 5 terminaux à la racine du projet (avec l'environnement venv activé).

Dans le premier terminal, démarrez le serveur (il écoute sur 127.0.0.1:8080) :

python -m server.server

Dans les quatre autres, lancez un client par terminal :

python -m clients.federated_client cleveland
python -m clients.federated_client hungarian
python -m clients.federated_client switzerland
python -m clients.federated_client va

Une fois l'entraînement terminé, le modèle final est sauvegardé dans
models/global_autoencoder.pth.

4. Évaluer et tester le modèle

python -m evaluation.evaluate_optimized_threshold
python -m evaluation.test_global_model
python -m evaluation.test_model

Pour tester une prédiction manuelle (avec 26 valeurs déjà prétraitées) :

python -m evaluation.predict_patient

Dépendances

Les bibliothèques nécessaires sont listées dans requirements.txt. Les versions
n'y sont pas figées : si vous souhaitez reproduire exactement une expérience
plus tard, pensez à noter vos versions de Python, PyTorch et Flower.
