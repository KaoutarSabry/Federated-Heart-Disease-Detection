
import sys
from pathlib import Path

import torch

# Ajouter la racine du projet au chemin Python
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from model.autoencoder import Autoencoder


INPUT_DIM = 26
LATENT_DIM = 8

model = Autoencoder(
    input_dim=INPUT_DIM,
    latent_dim=LATENT_DIM
)

# Simulation de 32 observations
x = torch.randn(32, INPUT_DIM)

# Passage dans le modèle
output = model(x)

print("=" * 50)
print("TEST DE L'AUTOENCODER")
print("=" * 50)

print("Input shape :", x.shape)
print("Output shape :", output.shape)

print(
    "Nombre de paramètres :",
    sum(p.numel() for p in model.parameters())
)

assert output.shape == x.shape

print("\nMODELE VALIDE !")
