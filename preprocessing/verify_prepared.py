import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CLIENTS = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]

for client in CLIENTS:

    print("\n" + "=" * 50)
    print("CLIENT :", client.upper())
    print("=" * 50)

    folder = BASE_DIR / "clients" / client / "prepared"

    X_train = np.load(folder / "X_train.npy")
    X_test = np.load(folder / "X_test.npy")

    y_train = np.load(folder / "y_train.npy")
    y_test = np.load(folder / "y_test.npy")

    print("X_train :", X_train.shape)
    print("X_test  :", X_test.shape)

    print("y_train :", y_train.shape)
    print("y_test  :", y_test.shape)

    print("Features :", X_train.shape[1])

    print("NaN Train :", np.isnan(X_train).sum())
    print("NaN Test :", np.isnan(X_test).sum())

    print("Inf Train :", np.isinf(X_train).sum())
    print("Inf Test :", np.isinf(X_test).sum())

    print("Labels Train :", np.unique(y_train))
    print("Labels Test :", np.unique(y_test))

    print("Valeurs des labels Train :")
    print(np.unique(y_train, return_counts=True))

print("\nVERIFICATION TERMINEE")