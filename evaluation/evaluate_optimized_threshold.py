import os
import sys
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from model.autoencoder import Autoencoder


# ==========================================
# CONFIGURATION
# ==========================================

CLIENTS = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]

INPUT_DIM = 26
LATENT_DIM = 8
DEVICE = torch.device("cpu")

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "models" / "global_autoencoder.pth")
    )
)

RESULTS_DIR = Path(
    os.getenv(
        "RESULTS_DIR",
        str(BASE_DIR / "results")
    )
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

print("=" * 65)
print("OPTIMISATION DU SEUIL GLOBAL")
print("=" * 65)

try:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
except TypeError:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

model = Autoencoder(
    input_dim=INPUT_DIM,
    latent_dim=LATENT_DIM
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()


# ==========================================
# ERREURS DE RECONSTRUCTION
# ==========================================

def reconstruction_errors(X):

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():

        output = model(X_tensor)

        errors = torch.mean(
            (X_tensor - output) ** 2,
            dim=1
        )

    return errors.cpu().numpy()


# ==========================================
# CHARGEMENT VALIDATION ET TEST
# ==========================================

validation_errors = []
validation_labels = []

client_data = {}

print("\nCHARGEMENT DES DONNEES")

for client in CLIENTS:

    folder = (
        BASE_DIR / "clients" / client / "prepared"
    )

    X_val = np.load(folder / "X_val.npy")
    y_val = np.load(folder / "y_val.npy")

    X_test = np.load(folder / "X_test.npy")
    y_test = np.load(folder / "y_test.npy")

    errors_val = reconstruction_errors(X_val)

    validation_errors.extend(errors_val.tolist())
    validation_labels.extend(y_val.tolist())

    client_data[client] = {
        "X_test": X_test,
        "y_test": y_test
    }

    print(
        f"{client.upper()} : "
        f"Validation={len(y_val)}, "
        f"Test={len(y_test)}"
    )

validation_errors = np.asarray(validation_errors)
validation_labels = np.asarray(validation_labels)

# ==========================================
# OPTIMISATION DU SEUIL AVEC F1
# ==========================================

print("\n" + "=" * 65)
print("RECHERCHE DU MEILLEUR SEUIL F1")
print("=" * 65)

candidates = np.unique(validation_errors)

best_threshold = None
best_f1 = -1
best_recall = 0
best_precision = 0

for threshold in candidates:

    predictions = (
        validation_errors > threshold
    ).astype(int)

    precision = precision_score(
        validation_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        validation_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        validation_labels,
        predictions,
        zero_division=0
    )

    if (
        f1 > best_f1
        or (
            np.isclose(f1, best_f1)
            and recall > best_recall
        )
    ):

        best_f1 = f1
        best_threshold = float(threshold)
        best_recall = recall
        best_precision = precision


print("\nMEILLEUR SEUIL F1")

print("Threshold :", best_threshold)
print("Validation Precision :", round(best_precision, 4))
print("Validation Recall :", round(best_recall, 4))
print("Validation F1 :", round(best_f1, 4))

# ==========================================
# EVALUATION DES QUATRE CLIENTS
# ==========================================

print("\n" + "=" * 65)
print("EVALUATION SUR LES DONNEES DE TEST")
print("=" * 65)

results = []

all_y = []
all_predictions = []
all_errors = []

for client in CLIENTS:

    data = client_data[client]

    X_test = data["X_test"]
    y_test = data["y_test"]

    errors = reconstruction_errors(X_test)

    predictions = (
        errors > best_threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        zero_division=0
    )

    f2 = fbeta_score(
        y_test, predictions,
        beta=2,
        zero_division=0
    )

    roc = (
        roc_auc_score(y_test, errors)
        if len(np.unique(y_test)) == 2
        else np.nan
    )

    pr = (
        average_precision_score(y_test, errors)
        if len(np.unique(y_test)) == 2
        else np.nan
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n" + "-" * 55)
    print("HOSPITAL :", client.upper())
    print("-" * 55)

    print("Accuracy :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("F2-score :", round(f2, 4))
    print("ROC-AUC :", round(roc, 4))
    print("PR-AUC :", round(pr, 4))

    print("\nConfusion Matrix:")
    print(cm)

    results.append({
        "Hospital": client,
        "Threshold": best_threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "F2-score": f2,
        "ROC-AUC": roc,
        "PR-AUC": pr,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    })

    all_y.extend(y_test.tolist())
    all_predictions.extend(predictions.tolist())
    all_errors.extend(errors.tolist())


# ==========================================
# RESULTATS GLOBAUX
# ==========================================

all_y = np.asarray(all_y)
all_predictions = np.asarray(all_predictions)
all_errors = np.asarray(all_errors)

global_cm = confusion_matrix(
    all_y,
    all_predictions,
    labels=[0, 1]
)

print("\n" + "=" * 65)
print("RESULTATS GLOBAUX OPTIMISES")
print("=" * 65)

print("Accuracy :", accuracy_score(all_y, all_predictions))

print("Precision :", precision_score(
    all_y, all_predictions, zero_division=0
))

print("Recall :", recall_score(
    all_y, all_predictions, zero_division=0
))

print("F1-score :", f1_score(
    all_y, all_predictions, zero_division=0
))

print("F2-score :", fbeta_score(
    all_y, all_predictions,
    beta=2, zero_division=0
))

print("ROC-AUC :", roc_auc_score(all_y, all_errors))

print("PR-AUC :", average_precision_score(all_y, all_errors))

print("\nMatrice de confusion globale :")
print(global_cm)


# ==========================================
# SAUVEGARDE
# ==========================================

df = pd.DataFrame(results)

df.to_csv(
    RESULTS_DIR / "optimized_evaluation.csv",
    index=False
)

print("\nTABLEAU FINAL")
print(df.to_string(index=False))

print("\nFichier sauvegarde :")
print(RESULTS_DIR / "optimized_evaluation.csv")

print("\nEVALUATION OPTIMISEE TERMINEE")
