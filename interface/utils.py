
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import streamlit as st

# Racine du projet
BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.predict_patient import (
    load_model,
    predict_patient,
    THRESHOLD
)

CLIENTS = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]


# Chargement du modele global
@st.cache_resource
def get_model():
    return load_model()


# Chargement du preprocesseur
@st.cache_resource
def get_preprocessor(client):

    if client not in CLIENTS:
        raise ValueError("Client inconnu.")

    path = (
        BASE_DIR / "clients" / client /
        "prepared" / "preprocessor.joblib"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Preprocesseur introuvable : {path}"
        )

    return joblib.load(path)


# Transformation des donnees brutes
def preprocess_patient(patient, client):

    preprocessor = get_preprocessor(client)

    features = preprocessor["features"]
    medians = preprocessor["medians"]
    scaler = preprocessor["scaler"]

    df = pd.DataFrame(
        [patient],
        columns=features
    )

    for col in features:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Regles du pretraitement original
    if client in ["switzerland", "va"]:
        df["chol"] = df["chol"].replace(
            0, np.nan
        )

    if client == "va":
        df["trestbps"] = df["trestbps"].replace(
            0, np.nan
        )

    # Indicateurs de valeurs manquantes
    missing = df.isna().to_numpy(
        dtype=np.float32
    )

    # Imputation avec les medianes sauvegardees
    df = df.fillna(medians)

    # Normalisation
    scaled = scaler.transform(
        df.to_numpy(dtype=np.float64)
    )

    # 13 mesures + 13 indicateurs
    values = np.concatenate(
        [scaled, missing],
        axis=1
    ).astype(np.float32)

    if values.shape != (1, 26):
        raise ValueError(
            "Dimension incorrecte."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Valeurs non valides apres pretraitement."
        )

    return values.reshape(-1)


# Prediction finale
def analyze_patient(patient, client):

    values = preprocess_patient(
        patient,
        client
    )

    model = get_model()

    error, prediction = predict_patient(
        model,
        values
    )

    return {
        "error": error,
        "threshold": THRESHOLD,
        "prediction": prediction,
        "is_anomaly": error > THRESHOLD,
        "client": client,
        "processed_values": values
    }


# Chargement des resultats experimentaux
@st.cache_data
def load_results():

    path = (
        BASE_DIR / "results" /
        "optimized_evaluation.csv"
    )

    return pd.read_csv(path)
