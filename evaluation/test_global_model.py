
import numpy as np
import torch
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from model.autoencoder import Autoencoder

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "global_autoencoder.pth"
DATA_DIR = BASE_DIR / "clients" / "cleveland" / "prepared"

INPUT_DIM = 26
LATENT_DIM = 8
THRESHOLD = 0.257748007774353

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check(condition, message):
    if not condition:
        raise RuntimeError("[ECHEC] " + message)
    print("[OK] " + message)


print("\n" + "=" * 60)
print("     TEST COMPLET DU MODELE GLOBAL FEDERE")
print("=" * 60)

# ==========================================
# 1. VERIFICATION DES FICHIERS
# ==========================================

X_TEST_PATH = DATA_DIR / "X_test.npy"
Y_TEST_PATH = DATA_DIR / "y_test.npy"

check(MODEL_PATH.exists(), "Modele global trouve")
check(X_TEST_PATH.exists(), "X_test trouve")
check(Y_TEST_PATH.exists(), "y_test trouve")

# ==========================================
# 2. CHARGEMENT DU MODELE
# ==========================================

model = Autoencoder(
    input_dim=INPUT_DIM,
    latent_dim=LATENT_DIM
).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

check("model_state_dict" in checkpoint, "Checkpoint valide")

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Round fédéré :", checkpoint.get("round", "Non disponible"))
check(True, "Modele global charge")

# ==========================================
# 3. CHARGEMENT DES DONNEES
# ==========================================

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH).reshape(-1).astype(int)

check(X_test.ndim == 2, "Format des donnees valide")
check(X_test.shape[1] == INPUT_DIM, "26 caracteristiques detectees")
check(len(X_test) == len(y_test), "Nombre de lignes coherent")
check(np.isfinite(X_test).all(), "Aucune valeur NaN ou infinie")

print("Nombre de patients :", len(X_test))

# ==========================================
# 4. TEST DE RECONSTRUCTION
# ==========================================

X_tensor = torch.tensor(
    X_test,
    dtype=torch.float32,
    device=DEVICE
)

with torch.no_grad():
    reconstructed = model(X_tensor)

check(
    reconstructed.shape == X_tensor.shape,
    "Reconstruction de meme dimension que les entrees"
)

errors = torch.mean(
    (X_tensor - reconstructed) ** 2,
    dim=1
).cpu().numpy()

check(np.isfinite(errors).all(), "Erreurs de reconstruction calculees")

# ==========================================
# 5. DETECTION DES ANOMALIES
# ==========================================

check(
    np.isin(y_test, [0, 1]).all(),
    "Etiquettes binaires valides"
)

y_pred = (errors > THRESHOLD).astype(int)

check(len(y_pred) == len(y_test), "Predictions generees")

print("\nEXEMPLES DE PREDICTIONS")
print("-" * 60)

for i in range(min(15, len(y_test))):
    print(
        f"Patient {i+1:02d} | "
        f"Reel: {y_test[i]} | "
        f"Prediction: {y_pred[i]} | "
        f"Erreur: {errors[i]:.6f}"
    )

# ==========================================
# 6. EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\n" + "=" * 60)
print("       PERFORMANCE DU MODELE GLOBAL")
print("=" * 60)

print(f"Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nMATRICE DE CONFUSION")
print(cm)

print("\nRAPPORT DE CLASSIFICATION")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Anomalie"],
    zero_division=0
))

# ==========================================
# 7. CONCLUSION
# ==========================================

print("=" * 60)
print("              TEST TERMINE")
print("=" * 60)

print("Patients testes :", len(y_test))
print("Anomalies detectees :", int(np.sum(y_pred == 1)))
print("Patients normaux :", int(np.sum(y_pred == 0)))
print("Seuil utilise :", THRESHOLD)

print("\n[OK] Le pipeline de prediction fonctionne.")
print("Attention : resultat experimental, pas un diagnostic medical.")
