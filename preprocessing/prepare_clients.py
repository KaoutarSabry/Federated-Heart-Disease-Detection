
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CLIENTS = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va"
]

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

TARGET = "label"

RANDOM_STATE = 42

INPUT_DIM = 26


# =====================================================
# CHARGEMENT DES DONNEES
# =====================================================

def load_client_data(client):

    file_path = (
        BASE_DIR / "clients" / client / "heart_disease.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip().str.lower()

    required = FEATURES + [TARGET]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{client}: colonnes absentes : {missing}"
        )

    df = df[required].copy()

    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)

    # Règles de nettoyage conservées
    if client in ["switzerland", "va"]:
        df["chol"] = df["chol"].replace(0, np.nan)

    if client == "va":
        df["trestbps"] = df["trestbps"].replace(0, np.nan)

    # Suppression uniquement des cibles manquantes
    df = df.dropna(subset=[TARGET])

    # Classification binaire
    df[TARGET] = (
        df[TARGET] > 0
    ).astype(np.int64)

    if df[TARGET].nunique() != 2:
        raise ValueError(
            f"{client}: les deux classes sont nécessaires."
        )

    return df


# =====================================================
# SEPARATION DES DONNEES
# =====================================================

client_data = {}

print("=" * 65)
print("PREPARATION DES QUATRE CLIENTS")
print("=" * 65)

for client in CLIENTS:

    print(f"\nCLIENT : {client.upper()}")

    df = load_client_data(client)

    X = df[FEATURES].copy()
    y = df[TARGET].to_numpy(dtype=np.int64)

    # 20 % TEST
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 20 % du reste pour validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    # Médianes calculées sur TRAIN uniquement
    medians = X_train.median().fillna(0)

    # Indicateurs de valeurs manquantes
    missing_train = X_train.isna().astype(np.float32)
    missing_val = X_val.isna().astype(np.float32)
    missing_test = X_test.isna().astype(np.float32)

    # Imputation
    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)
    X_test = X_test.fillna(medians)

    # Conversion
    client_data[client] = {
        "X_train": X_train.to_numpy(dtype=np.float64),
        "X_val": X_val.to_numpy(dtype=np.float64),
        "X_test": X_test.to_numpy(dtype=np.float64),

        "missing_train": missing_train.to_numpy(),
        "missing_val": missing_val.to_numpy(),
        "missing_test": missing_test.to_numpy(),

        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,

        "medians": medians.to_dict()
    }

    print("Train :", len(y_train))
    print("Validation :", len(y_val))
    print("Test :", len(y_test))

    print("Normaux train :", np.sum(y_train == 0))
    print("Anormaux train :", np.sum(y_train == 1))


# =====================================================
# NORMALISATION COMMUNE
# =====================================================

print("\n" + "=" * 65)
print("CALCUL DU SCALER COMMUN")
print("=" * 65)

all_train = np.concatenate(
    [
        client_data[c]["X_train"]
        for c in CLIENTS
    ],
    axis=0
)

scaler = StandardScaler()

scaler.fit(all_train)

print("Scaler commun calcule.")
print("Nombre de features :", len(FEATURES))


# =====================================================
# SAUVEGARDE DES DONNEES PREPAREES
# =====================================================

for client in CLIENTS:

    data = client_data[client]

    X_train_scaled = scaler.transform(data["X_train"])
    X_val_scaled = scaler.transform(data["X_val"])
    X_test_scaled = scaler.transform(data["X_test"])

    X_train_final = np.concatenate(
        [X_train_scaled, data["missing_train"]],
        axis=1
    ).astype(np.float32)

    X_val_final = np.concatenate(
        [X_val_scaled, data["missing_val"]],
        axis=1
    ).astype(np.float32)

    X_test_final = np.concatenate(
        [X_test_scaled, data["missing_test"]],
        axis=1
    ).astype(np.float32)

    # Vérification des dimensions
    assert X_train_final.shape[1] == INPUT_DIM
    assert X_val_final.shape[1] == INPUT_DIM
    assert X_test_final.shape[1] == INPUT_DIM

    # Vérification des valeurs numériques
    for name, array in [
        ("Train", X_train_final),
        ("Validation", X_val_final),
        ("Test", X_test_final)
    ]:

        if not np.isfinite(array).all():
            raise ValueError(
                f"{client}: valeurs invalides dans {name}"
            )

    output_dir = (
        BASE_DIR / "clients" / client / "prepared"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarde X
    np.save(output_dir / "X_train.npy", X_train_final)
    np.save(output_dir / "X_val.npy", X_val_final)
    np.save(output_dir / "X_test.npy", X_test_final)

    # Sauvegarde y
    np.save(output_dir / "y_train.npy", data["y_train"])
    np.save(output_dir / "y_val.npy", data["y_val"])
    np.save(output_dir / "y_test.npy", data["y_test"])

    # Préprocesseur
    preprocessor = {
        "features": FEATURES,
        "medians": data["medians"],
        "scaler": scaler,
        "input_dim": INPUT_DIM,
        "preprocessing_type": "shared_standard_scaler",
        "random_state": RANDOM_STATE
    }

    joblib.dump(
        preprocessor,
        output_dir / "preprocessor.joblib"
    )

    print(f"\n{client.upper()} :")
    print("Train :", X_train_final.shape)
    print("Validation :", X_val_final.shape)
    print("Test :", X_test_final.shape)


# =====================================================
# FIN
# =====================================================

print("\n" + "=" * 65)
print("PRETRAITEMENT TERMINE AVEC SUCCES")
print("=" * 65)

print("Clients :", len(CLIENTS))
print("Features par observation :", INPUT_DIM)

