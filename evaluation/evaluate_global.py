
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
    confusion_matrix,
    classification_report
)

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from model.autoencoder import Autoencoder

CLIENTS = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]

INPUT_DIM = 26
LATENT_DIM = 8

DEVICE = torch.device("cpu")

MODEL_PATH = BASE_DIR / "models" / "global_autoencoder.pth"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# CHARGEMENT DU MODELE GLOBAL
# =====================================================

print("=" * 65)
print("EVALUATION DU MODELE GLOBAL - OPTIMISATION F1")
print("=" * 65)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Modele introuvable : {MODEL_PATH}"
    )

model = Autoencoder(
    input_dim=INPUT_DIM,
    latent_dim=LATENT_DIM
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

print("\nModele global charge avec succes !")


# =====================================================
# CALCUL DES ERREURS DE RECONSTRUCTION
# =====================================================

def reconstruction_errors(X):

    X_tensor = torch.as_tensor(
        X,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        reconstructed = model(X_tensor)

        errors = torch.mean(
            (X_tensor - reconstructed) ** 2,
            dim=1
        )

    return errors.cpu().numpy()


# =====================================================
# CHARGEMENT DES DONNEES DE VALIDATION ET TEST
# =====================================================

client_data = {}

validation_errors = []
validation_labels = []

print("\n" + "=" * 65)
print("CHARGEMENT DES DONNEES")
print("=" * 65)

for client in CLIENTS:

    folder = BASE_DIR / "clients" / client / "prepared"

    required_files = [
        "X_val.npy",
        "y_val.npy",
        "X_test.npy",
        "y_test.npy"
    ]

    for filename in required_files:
        file_path = folder / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {file_path}"
            )

    X_val = np.load(folder / "X_val.npy")
    y_val = np.load(folder / "y_val.npy").reshape(-1)

    X_test = np.load(folder / "X_test.npy")
    y_test = np.load(folder / "y_test.npy").reshape(-1)

    if len(X_val) != len(y_val):
        raise ValueError(
            f"Dimensions incompatibles pour validation : {client}"
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            f"Dimensions incompatibles pour test : {client}"
        )

    if not np.all(np.isin(y_val, [0, 1])):
        raise ValueError(f"Labels invalides en validation : {client}")

    if not np.all(np.isin(y_test, [0, 1])):
        raise ValueError(f"Labels invalides en test : {client}")

    val_errors = reconstruction_errors(X_val)

    validation_errors.extend(val_errors.tolist())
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


validation_errors = np.asarray(
    validation_errors,
    dtype=np.float64
)

validation_labels = np.asarray(
    validation_labels,
    dtype=int
)

if len(np.unique(validation_labels)) != 2:
    raise ValueError(
        "La validation doit contenir les deux classes : 0 et 1."
    )


# =====================================================
# RECHERCHE DU MEILLEUR SEUIL F1
# =====================================================

print("\n" + "=" * 65)
print("RECHERCHE DU MEILLEUR SEUIL F1")
print("=" * 65)

candidates = np.unique(validation_errors)

best_threshold = None
best_f1 = -1
best_precision = 0
best_recall = 0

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
        best_precision = precision
        best_recall = recall


print("\nMEILLEUR SEUIL TROUVE")

print("Threshold :", best_threshold)
print("Validation Precision :", round(best_precision, 4))
print("Validation Recall :", round(best_recall, 4))
print("Validation F1 :", round(best_f1, 4))


# =====================================================
# EVALUATION SUR LES DONNEES DE TEST
# =====================================================

print("\n" + "=" * 65)
print("EVALUATION SUR LES DONNEES DE TEST")
print("=" * 65)

results = []

all_true = []
all_pred = []
all_scores = []

for client in CLIENTS:

    data = client_data[client]

    X_test = data["X_test"]
    y_test = data["y_test"]

    test_errors = reconstruction_errors(X_test)

    # Erreur > seuil : observation anormale
    y_pred = (
        test_errors > best_threshold
    ).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f2 = fbeta_score(
        y_test,
        y_pred,
        beta=2,
        zero_division=0
    )

    if len(np.unique(y_test)) == 2:

        roc_auc = roc_auc_score(
            y_test,
            test_errors
        )

        pr_auc = average_precision_score(
            y_test,
            test_errors
        )

    else:
        roc_auc = np.nan
        pr_auc = np.nan

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n" + "-" * 60)
    print("HOSPITAL :", client.upper())
    print("-" * 60)

    print("Seuil global F1 :", round(best_threshold, 6))

    print("Accuracy :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("F2-score :", round(f2, 4))
    print("ROC-AUC :", round(roc_auc, 4))
    print("PR-AUC :", round(pr_auc, 4))

    print("\nMatrice de confusion :")
    print(cm)

    print("\nRapport de classification :")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Anormal"],
            zero_division=0
        )
    )

    results.append({
        "Hospital": client,
        "Threshold_type": "GLOBAL_F1",
        "Threshold": best_threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "F2-score": f2,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Normal_test": int(np.sum(y_test == 0)),
        "Abnormal_test": int(np.sum(y_test == 1))
    })

    all_true.extend(y_test.tolist())
    all_pred.extend(y_pred.tolist())
    all_scores.extend(test_errors.tolist())


# =====================================================
# RESULTATS GLOBAUX
# =====================================================

all_true = np.asarray(all_true)
all_pred = np.asarray(all_pred)
all_scores = np.asarray(all_scores)

global_accuracy = accuracy_score(
    all_true,
    all_pred
)

global_precision = precision_score(
    all_true,
    all_pred,
    zero_division=0
)

global_recall = recall_score(
    all_true,
    all_pred,
    zero_division=0
)

global_f1 = f1_score(
    all_true,
    all_pred,
    zero_division=0
)

global_f2 = fbeta_score(
    all_true,
    all_pred,
    beta=2,
    zero_division=0
)

global_roc = roc_auc_score(
    all_true,
    all_scores
)

global_pr = average_precision_score(
    all_true,
    all_scores
)

global_cm = confusion_matrix(
    all_true,
    all_pred,
    labels=[0, 1]
)

print("\n" + "=" * 65)
print("RESULTATS GLOBAUX OPTIMISES")
print("=" * 65)

print("Nombre total :", len(all_true))
print("Seuil F1 :", round(best_threshold, 6))

print("Accuracy :", round(global_accuracy, 4))
print("Precision :", round(global_precision, 4))
print("Recall :", round(global_recall, 4))
print("F1-score :", round(global_f1, 4))
print("F2-score :", round(global_f2, 4))
print("ROC-AUC :", round(global_roc, 4))
print("PR-AUC :", round(global_pr, 4))

print("\nMatrice de confusion globale :")
print(global_cm)


# =====================================================
# SAUVEGARDE DES RESULTATS
# =====================================================

df_results = pd.DataFrame(results)

csv_path = RESULTS_DIR / "global_evaluation.csv"

df_results.to_csv(
    csv_path,
    index=False
)

summary = pd.DataFrame([{
    "Hospital": "GLOBAL",
    "Threshold_type": "GLOBAL_F1",
    "Threshold": best_threshold,
    "Accuracy": global_accuracy,
    "Precision": global_precision,
    "Recall": global_recall,
    "F1-score": global_f1,
    "F2-score": global_f2,
    "ROC-AUC": global_roc,
    "PR-AUC": global_pr,
    "TN": int(global_cm[0, 0]),
    "FP": int(global_cm[0, 1]),
    "FN": int(global_cm[1, 0]),
    "TP": int(global_cm[1, 1]),
    "Normal_test": int(np.sum(all_true == 0)),
    "Abnormal_test": int(np.sum(all_true == 1))
}])

summary_path = RESULTS_DIR / "global_summary.csv"

summary.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 65)
print("TABLEAU FINAL")
print("=" * 65)

print(df_results.to_string(index=False))

print("\nFICHIERS SAUVEGARDES :")
print(csv_path)
print(summary_path)

print("\nEVALUATION GLOBALE TERMINEE AVEC SUCCES !")
