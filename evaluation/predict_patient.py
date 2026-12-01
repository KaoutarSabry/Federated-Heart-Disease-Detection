
import sys
from pathlib import Path

import numpy as np
import torch

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from model.autoencoder import Autoencoder

MODEL_PATH = BASE_DIR / "models" / "global_autoencoder.pth"

DEVICE = torch.device("cpu")
THRESHOLD = 0.257748007774353
INPUT_DIM = 26

# =====================================================
# CHARGEMENT DU MODELE
# =====================================================

def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = Autoencoder(
        input_dim=checkpoint["input_dim"],
        latent_dim=checkpoint["latent_dim"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


# =====================================================
# SAISIE D'UN NOUVEAU PATIENT
# =====================================================

def enter_patient():

    print("\n" + "=" * 60)
    print("             NOUVEAU PATIENT")
    print("=" * 60)

    print("Saisissez 26 valeurs numeriques.")
    print("Pour ce test technique, utilisez des valeurs")
    print("dans l'echelle de vos donnees preprocessées.")
    print("Ces valeurs ne constituent pas un formulaire clinique.")

    values = []

    for i in range(INPUT_DIM):

        while True:
            try:
                value = float(input(f"Caracteristique {i+1} : "))

                if not np.isfinite(value):
                    print("Valeur invalide.")
                    continue

                values.append(value)
                break

            except ValueError:
                print("Entrez un nombre valide.")

    return np.array(values, dtype=np.float32)


# =====================================================
# PREDICTION
# =====================================================

def predict_patient(model, values):

    x = torch.tensor(
        values,
        dtype=torch.float32
    ).reshape(1, INPUT_DIM)

    with torch.no_grad():

        reconstruction = model(x)

        error = torch.mean(
            (x - reconstruction) ** 2
        ).item()

    prediction = (
        "ANOMALIE DETECTEE"
        if error > THRESHOLD
        else "AUCUNE ANOMALIE DETECTEE"
    )

    return error, prediction


# =====================================================
# PROGRAMME PRINCIPAL
# =====================================================

def main():

    print("=" * 60)
    print("       HEART DISEASE - FEDERATED LEARNING")
    print("              NOUVEAU PATIENT")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modele introuvable : {MODEL_PATH}"
        )

    model = load_model()

    print("\n[OK] Modele global charge.")
    print("[OK] Architecture : 26 -> 16 -> 8 -> 16 -> 26")

    while True:

        values = enter_patient()

        error, prediction = predict_patient(model, values)

        print("\n" + "=" * 60)
        print("                 RESULTAT")
        print("=" * 60)

        print("Nombre de caracteristiques :", len(values))
        print(f"Erreur de reconstruction : {error:.6f}")
        print(f"Seuil : {THRESHOLD:.6f}")
        print("Detection :", prediction)

        print("\n[OK] Le modele a traite le nouvel echantillon.")

        print("\nATTENTION : test technique uniquement.")
        print("Ce resultat ne constitue pas un diagnostic medical.")

        print("=" * 60)

        again = input(
            "\nTester un autre echantillon ? (o/n) : "
        ).lower().strip()

        if again != "o":
            print("\nFin du programme.")
            break


if __name__ == "__main__":
    main()
