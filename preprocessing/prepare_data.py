
import pandas as pd
from pathlib import Path

# Chemin principal du projet
BASE_DIR = Path(__file__).resolve().parent.parent

# Dossier contenant les datasets originaux
DATASET_DIR = BASE_DIR / "dataset"

# Dossier contenant les données préparées des clients
CLIENTS_DIR = BASE_DIR / "clients"

# Colonnes du dataset Heart Disease
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

# Correspondance entre les hôpitaux et leurs fichiers
HOSPITALS = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data"
}


def prepare_hospital(name, filename):

    print(f"\n========== {name.upper()} ==========")

    # Lire le fichier original
    file_path = DATASET_DIR / filename

    df = pd.read_csv(
        file_path,
        header=None,
        names=COLUMNS,
        na_values="?"
    )

    # Remplacer les valeurs manquantes par la médiane
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].isna().any():
            df[column] = df[column].fillna(df[column].median())

    # Séparer les caractéristiques et la cible
    X = df.drop(columns=["num"])

    # Détection des anomalies :
    # 0 = normal, valeurs supérieures à 0 = anomalie
    y = (df["num"] > 0).astype(int)

    # Créer le dossier du client
    client_dir = CLIENTS_DIR / name
    client_dir.mkdir(parents=True, exist_ok=True)

    # Enregistrer les données préparées
    X["label"] = y

    output_path = client_dir / "heart_disease.csv"
    X.to_csv(output_path, index=False)

    print("Nombre de patients :", len(df))
    print("Nombre de caractéristiques :", len(df.columns) - 1)
    print("Valeurs manquantes :", df.isna().sum().sum())
    print("Patients normaux :", (y == 0).sum())
    print("Patients anormaux :", (y == 1).sum())
    print("Fichier enregistré :", output_path)


def main():

    print("PREPARATION DES 4 DATASETS HOSPITALIERS")

    for name, filename in HOSPITALS.items():
        prepare_hospital(name, filename)

    print("\nPréparation terminée !")


if __name__ == "__main__":
    main()
