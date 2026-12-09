import os
import time
import sys
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

import flwr as fl


# =====================================================
# CHEMINS ET IMPORTS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from model.autoencoder import Autoencoder


# =====================================================
# CONFIGURATION
# =====================================================

INPUT_DIM = 26
LATENT_DIM = 8

BATCH_SIZE = 16
LOCAL_EPOCHS = 2
LEARNING_RATE = 0.0005

DEVICE = torch.device("cpu")

CLIENTS = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]
TRAINING_DELAY = float(
    os.getenv("TRAINING_DELAY", "0")
)
torch.manual_seed(42)
np.random.seed(42)

SERVER_ADDRESS = os.getenv(
    "FLOWER_SERVER_ADDRESS",
    "127.0.0.1:8080"
)
# =====================================================
# CLIENT FEDERE
# =====================================================

class HeartDiseaseClient(fl.client.NumPyClient):

    def __init__(self, client_name):

        self.client_name = client_name

        self.client_dir = (
            BASE_DIR
            / "clients"
            / client_name
            / "prepared"
        )

        if not self.client_dir.exists():
            raise FileNotFoundError(self.client_dir)

        # ---------------------------------------------
        # CHARGEMENT DES DONNEES
        # ---------------------------------------------

        self.X_train = np.load(
            self.client_dir / "X_train.npy"
        ).astype(np.float32)

        self.y_train = np.load(
            self.client_dir / "y_train.npy"
        ).reshape(-1)

        self.X_val = np.load(
            self.client_dir / "X_val.npy"
        ).astype(np.float32)

        self.y_val = np.load(
            self.client_dir / "y_val.npy"
        ).reshape(-1)

        # ---------------------------------------------
        # VERIFICATION DES DONNEES
        # ---------------------------------------------

        if self.X_train.ndim != 2:
            raise ValueError("X_train doit être une matrice.")

        if self.X_val.ndim != 2:
            raise ValueError("X_val doit être une matrice.")

        if self.X_train.shape[1] != INPUT_DIM:
            raise ValueError(
                f"{client_name}: X_train doit avoir "
                f"{INPUT_DIM} caractéristiques."
            )

        if self.X_val.shape[1] != INPUT_DIM:
            raise ValueError(
                f"{client_name}: X_val doit avoir "
                f"{INPUT_DIM} caractéristiques."
            )

        if len(self.X_train) != len(self.y_train):
            raise ValueError("Dimensions train incompatibles.")

        if len(self.X_val) != len(self.y_val):
            raise ValueError("Dimensions validation incompatibles.")

        if not np.isfinite(self.X_train).all():
            raise ValueError("X_train contient des valeurs invalides.")

        if not np.isfinite(self.X_val).all():
            raise ValueError("X_val contient des valeurs invalides.")

        # ---------------------------------------------
        # APPRENTISSAGE UNIQUEMENT SUR LES NORMAUX
        # ---------------------------------------------

        X_normal = self.X_train[self.y_train == 0]

        X_val_normal = self.X_val[self.y_val == 0]

        if len(X_normal) == 0:
            raise ValueError(
                f"{client_name}: aucune observation normale "
                "dans les données d'entraînement."
            )

        if len(X_val_normal) == 0:
            raise ValueError(
                f"{client_name}: aucune observation normale "
                "dans les données de validation."
            )

        self.train_dataset = TensorDataset(
            torch.tensor(
                X_normal,
                dtype=torch.float32
            )
        )

        self.val_dataset = TensorDataset(
            torch.tensor(
                X_val_normal,
                dtype=torch.float32
            )
        )

        # ---------------------------------------------
        # MODELE
        # ---------------------------------------------

        self.model = Autoencoder(
            input_dim=INPUT_DIM,
            latent_dim=LATENT_DIM
        ).to(DEVICE)

        # ---------------------------------------------
        # INFORMATIONS
        # ---------------------------------------------

        print("\n" + "=" * 60)
        print("CLIENT :", self.client_name.upper())
        print("=" * 60)

        print("Train total :", len(self.X_train))
        print("Train normal :", len(X_normal))
        print("Train anormal :", np.sum(self.y_train == 1))

        print("Validation totale :", len(self.X_val))
        print("Validation normale :", len(X_val_normal))

        print("Nombre de caractéristiques :", INPUT_DIM)

    # =================================================
    # RECUPERATION DES PARAMETRES
    # =================================================

    def get_parameters(self, config):

        return [
            value.detach().cpu().numpy().copy()
            for value in self.model.state_dict().values()
        ]

    # =================================================
    # RECEPTION DES PARAMETRES DU SERVEUR
    # =================================================

    def set_parameters(self, parameters):

        state_dict = self.model.state_dict()

        if len(parameters) != len(state_dict):
            raise ValueError(
                "Nombre de paramètres reçu incorrect."
            )

        new_state_dict = {}

        for (key, old_value), new_value in zip(
            state_dict.items(),
            parameters
        ):

            new_value = np.asarray(new_value)

            if new_value.shape != tuple(old_value.shape):
                raise ValueError(
                    f"Forme incorrecte pour {key}: "
                    f"{new_value.shape} au lieu de "
                    f"{tuple(old_value.shape)}"
                )

            new_state_dict[key] = torch.as_tensor(
                new_value,
                dtype=old_value.dtype
            )

        self.model.load_state_dict(
            new_state_dict,
            strict=True
        )

    # =================================================
    # ENTRAINEMENT LOCAL
    # =================================================

    def fit(self, parameters, config):

        # Réception du modèle global
        self.set_parameters(parameters)

        round_number = config.get(
            "server_round",
            0
        )

        print(
            f"[{self.client_name.upper()}] "
            f"DEBUT ROUND {round_number}",
            flush=True
        )

        # Delai configurable pour les tests de panne
        if TRAINING_DELAY > 0:
            time.sleep(TRAINING_DELAY)

        # DataLoader local
        loader = DataLoader(
            self.train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        criterion = nn.MSELoss()

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=LEARNING_RATE
        )

        self.model.train()

        epoch_losses = []

        # Entraînement local
        for epoch in range(LOCAL_EPOCHS):

            total_loss = 0.0
            total_samples = 0

            for (batch,) in loader:

                batch = batch.to(DEVICE)

                optimizer.zero_grad()

                reconstructed = self.model(batch)

                loss = criterion(
                    reconstructed,
                    batch
                )

                loss.backward()

                optimizer.step()

                total_loss += loss.item() * len(batch)

                total_samples += len(batch)

            average_loss = total_loss / total_samples

            epoch_losses.append(average_loss)

        final_loss = float(np.mean(epoch_losses))

        print(
            f"[{self.client_name.upper()}] "
            f"Round {round_number} | "
            f"Loss : {final_loss:.6f}"
        )

        # Retour des paramètres locaux au serveur
        return (
            self.get_parameters(config),

            # Nombre d'observations normales utilisées
            len(self.train_dataset),

            {
                "train_loss": final_loss,
                "local_epochs": LOCAL_EPOCHS
            }
        )

    # =================================================
    # EVALUATION LOCALE FLOWER
    # =================================================

    def evaluate(self, parameters, config):

        self.set_parameters(parameters)

        self.model.eval()

        criterion = nn.MSELoss(reduction="sum")

        total_loss = 0.0
        total_samples = 0

        loader = DataLoader(
            self.val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        with torch.no_grad():

            for (batch,) in loader:

                batch = batch.to(DEVICE)

                reconstructed = self.model(batch)

                loss = criterion(
                    reconstructed,
                    batch
                )

                total_loss += loss.item()

                total_samples += len(batch)

        average_loss = total_loss / (
            total_samples * INPUT_DIM
        )

        return (
            float(average_loss),
            total_samples,
            {
                "validation_loss": float(average_loss)
            }
        )


# =====================================================
# DEMARRAGE DU CLIENT
# =====================================================

def main():

    if len(sys.argv) != 2:

        print(
            "Utilisation : "
            "python -m clients.federated_client cleveland"
        )

        sys.exit(1)

    client_name = sys.argv[1].lower()

    if client_name not in CLIENTS:
        raise ValueError(
            f"Client invalide : {client_name}"
        )

    client = HeartDiseaseClient(client_name)

    print("\nConnexion au serveur Flower...")

    fl.client.start_client(
        server_address=SERVER_ADDRESS,
        client=client.to_client()
    )


if __name__ == "__main__":
    main()
