
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

from model.autoencoder import Autoencoder


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CLIENTS = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]

INPUT_DIM = 26
LATENT_DIM = 8
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. ENTRAINEMENT D'UN CLIENT
# ==========================================

def train_client(client_name):

    print(f"\n========== CLIENT : {client_name.upper()} ==========")

    prepared_dir = BASE_DIR / "clients" / client_name / "prepared"

    # Charger les données locales
    X_train = np.load(prepared_dir / "X_train.npy")
    y_train = np.load(prepared_dir / "y_train.npy")

    print("Données chargées :", X_train.shape)

    # Sélectionner uniquement les observations normales
    X_normal = X_train[y_train == 0]

    print("Observations normales :", len(X_normal))

    if len(X_normal) == 0:
        print("Aucune observation normale. Client ignoré.")
        return

    # Conversion en tenseurs PyTorch
    X_tensor = torch.tensor(
        X_normal,
        dtype=torch.float32
    )

    dataset = TensorDataset(X_tensor)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Initialisation du modèle
    model = Autoencoder(
        input_dim=INPUT_DIM,
        latent_dim=LATENT_DIM
    ).to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Entraînement
    model.train()

    for epoch in range(EPOCHS):

        total_loss = 0

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            reconstructed = model(batch)

            loss = criterion(reconstructed, batch)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * batch.size(0)

        average_loss = total_loss / len(dataset)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.6f}"
        )

    # Sauvegarde du modèle local
    model_path = prepared_dir / "autoencoder_local.pth"

    torch.save(model.state_dict(), model_path)

    print("Modèle sauvegardé :", model_path)


# ==========================================
# 3. ENTRAINEMENT DES QUATRE CLIENTS
# ==========================================

def main():

    print("DEVICE :", DEVICE)

    for client in CLIENTS:
        train_client(client)

    print("\n========== ENTRAINEMENT TERMINE ==========")


if __name__ == "__main__":
    main()
