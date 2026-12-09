import os
import sys
import numpy as np
import torch
import flwr as fl

from pathlib import Path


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

NUM_ROUNDS = int(
    os.getenv("NUM_ROUNDS", "20")
)
NUM_CLIENTS = 4

SERVER_ADDRESS = os.getenv(
    "FLOWER_SERVER_ADDRESS",
    "127.0.0.1:8080"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

GLOBAL_MODEL_PATH = (
    MODEL_DIR / "global_autoencoder.pth"
)

torch.manual_seed(42)
np.random.seed(42)


# =====================================================
# CREATION DU MODELE INITIAL
# =====================================================

initial_model = Autoencoder(
    input_dim=INPUT_DIM,
    latent_dim=LATENT_DIM
)

initial_parameters = fl.common.ndarrays_to_parameters(
    [
        value.detach().cpu().numpy()
        for value in initial_model.state_dict().values()
    ]
)


# =====================================================
# STRATEGIE FEDAVG
# =====================================================

class SaveModelStrategy(fl.server.strategy.FedAvg):

    def aggregate_fit(
        self,
        server_round,
        results,
        failures
    ):

        print("\n" + "=" * 65)
        print(f"AGREGATION DU ROUND {server_round}")
        print("=" * 65)

        print("Clients ayant répondu :", len(results))
        print("Echecs :", len(failures))

        # ---------------------------------------------
        # VERIFICATION DES QUATRE CLIENTS
        # ---------------------------------------------

        if len(results) != NUM_CLIENTS or len(failures) > 0:

            print(
                "AGREGATION ANNULEE : "
                "les quatre clients n'ont pas tous réussi."
            )

            return None, {}

        # ---------------------------------------------
        # AGREGATION FEDAVG
        # ---------------------------------------------

        aggregated_result = super().aggregate_fit(
            server_round,
            results,
            failures
        )

        if aggregated_result is None:

            print("Aucune aggregation disponible.")

            return None, {}

        parameters, metrics = aggregated_result

        if parameters is None:

            print("Paramètres globaux absents.")

            return None, {}

        # ---------------------------------------------
        # CONVERSION DES PARAMETRES
        # ---------------------------------------------

        ndarrays = fl.common.parameters_to_ndarrays(
            parameters
        )

        model = Autoencoder(
            input_dim=INPUT_DIM,
            latent_dim=LATENT_DIM
        )

        state_dict = model.state_dict()

        if len(ndarrays) != len(state_dict):
            raise ValueError(
                "Nombre de paramètres globaux incorrect."
            )

        new_state_dict = {}

        for (key, old_value), new_value in zip(
            state_dict.items(),
            ndarrays
        ):

            new_value = np.asarray(new_value)

            if new_value.shape != tuple(old_value.shape):
                raise ValueError(
                    f"Forme incorrecte pour {key}."
                )

            new_state_dict[key] = torch.as_tensor(
                new_value,
                dtype=old_value.dtype
            )

        model.load_state_dict(
            new_state_dict,
            strict=True
        )

        # ---------------------------------------------
        # SAUVEGARDE DU MODELE GLOBAL
        # ---------------------------------------------

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "input_dim": INPUT_DIM,
            "latent_dim": LATENT_DIM,
            "round": server_round,
            "num_clients": NUM_CLIENTS,
            "strategy": "FedAvg"
        }

        temporary_path = (
            MODEL_DIR / "global_autoencoder.tmp"
        )

        torch.save(
            checkpoint,
            temporary_path
        )

        temporary_path.replace(
            GLOBAL_MODEL_PATH
        )

        print("\nMODELE GLOBAL SAUVEGARDE !")

        print("Round :", server_round)
        print("Chemin :", GLOBAL_MODEL_PATH)

        return parameters, metrics


# =====================================================
# STRATEGIE FEDAVG
# =====================================================

def fit_config(server_round):

    return {
        "server_round": server_round
    }


strategy = SaveModelStrategy(

    fraction_fit=1.0,

    fraction_evaluate=0.0,

    min_fit_clients=NUM_CLIENTS,

    min_available_clients=NUM_CLIENTS,

    initial_parameters=initial_parameters,

    on_fit_config_fn=fit_config,

    accept_failures=False
)


# =====================================================
# DEMARRAGE DU SERVEUR
# =====================================================

def main():

    print("=" * 65)
    print("SERVEUR FEDERE - HEART DISEASE")
    print("=" * 65)

    print("Nombre de clients :", NUM_CLIENTS)
    print("Nombre de rounds :", NUM_ROUNDS)
    print("Adresse :", SERVER_ADDRESS)

    print("Architecture : 26 -> 16 -> 8 -> 16 -> 26")

    print("Strategie : Federated Averaging (FedAvg)")

    print("\nEn attente des quatre clients...\n")

    fl.server.start_server(

        server_address=SERVER_ADDRESS,

        config=fl.server.ServerConfig(
            num_rounds=NUM_ROUNDS
        ),

        strategy=strategy
    )

    print("\n" + "=" * 65)
    print("ENTRAINEMENT FEDERE TERMINE")
    print("=" * 65)

    if GLOBAL_MODEL_PATH.exists():

        print(
            "Modele global disponible :",
            GLOBAL_MODEL_PATH
        )

    else:

        print(
            "ATTENTION : aucun modele global sauvegarde."
        )


if __name__ == "__main__":
    main()
