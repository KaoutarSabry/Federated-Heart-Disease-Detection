
import torch
import torch.nn as nn


class Autoencoder(nn.Module):

    def __init__(self, input_dim=26, latent_dim=8):

        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # ENCODER
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),

            nn.Linear(16, latent_dim),
            nn.ReLU()
        )

        # DECODER
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),

            nn.Linear(16, input_dim)
        )

    def forward(self, x):

        encoded = self.encoder(x)

        decoded = self.decoder(encoded)

        return decoded
