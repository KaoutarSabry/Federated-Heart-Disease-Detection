from pathlib import Path

import numpy as np
import torch

from evaluation.predict_patient import (
    load_model,
    THRESHOLD
)

model = load_model()

clients = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]

for client in clients:

    path = Path("clients") / client / "prepared"

    X = np.load(path / "X_test.npy")
    y = np.load(path / "y_test.npy")

    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float32)
        reconstructed = model(x)

        errors = torch.mean(
            (x - reconstructed) ** 2,
            dim=1
        ).numpy()

    predictions = (errors > THRESHOLD).astype(int)

    normal_indices = np.where(
        (y == 0) & (predictions == 0)
    )[0]

    print("\n" + "=" * 50)
    print("Centre :", client)
    print("Nombre de tests :", len(y))
    print("Predictions normales :", np.sum(predictions == 0))
    print("Predictions anormales :", np.sum(predictions == 1))
    print("Vrais negatifs :", len(normal_indices))

    if len(normal_indices) > 0:

        i = normal_indices[0]

        print("Index exemple normal :", i)
        print("Erreur :", errors[i])
        print("Seuil :", THRESHOLD)
        print("Resultat : AUCUNE ANOMALIE DETECTEE")

    else:
        print("Aucun vrai negatif trouve.")
