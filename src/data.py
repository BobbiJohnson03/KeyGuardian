"""
Krok 1b - Modul danych.

Laczy probki wlasciciela (owner_samples.csv, klasa 1) z uzytkownikami
benchmarku CMU (DSL-StrongPasswordData.csv, klasa 0 = intruzi), normalizuje
cechy (z-score liczony na zbiorze treningowym), dzieli na train/test
(stratyfikowany) i wyznacza wagi klas dla niezbalansowanego problemu.

Zaleznosci: tylko biblioteki standardowe + numpy (bez frameworkow ML).

Szybki podglad:
    python src/data.py
"""

import csv
import os

import numpy as np

# ---------------------------------------------------------------------------
# Sciezki domyslne
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "data"))
CMU_PATH = os.path.join(_DATA_DIR, "DSL-StrongPasswordData.csv")
OWNER_PATH = os.path.join(_DATA_DIR, "owner_samples.csv")

# Pierwsze 3 kolumny to metadane, reszta to cechy czasowe.
META_COLS = ["subject", "sessionIndex", "rep"]


def load_csv(path):
    """Wczytuje plik w formacie CMU.

    Zwraca: (subjects, X, feature_names)
      subjects       - np.ndarray[str], identyfikatory uzytkownikow
      X              - np.ndarray[float], macierz cech (n_probek, n_cech)
      feature_names  - lista nazw kolumn cech
    """
    if not os.path.exists(path):
        raise FileNotFoundError("Brak pliku: {}".format(path))

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        feature_names = header[len(META_COLS):]
        subjects = []
        rows = []
        for row in reader:
            if not row:
                continue
            subjects.append(row[0])
            rows.append([float(v) for v in row[len(META_COLS):]])

    return np.array(subjects), np.array(rows, dtype=np.float64), feature_names


def build_dataset(owner_path=OWNER_PATH, cmu_path=CMU_PATH,
                  impostor_per_user=5, seed=42):
    """Buduje zbior: wlasciciel (1) vs intruzi z CMU (0).

    impostor_per_user - ile probek pobrac od kazdego uzytkownika CMU
                        (kontrola niezbalansowania klas).

    Zwraca: (X, y, feature_names, info)
    """
    rng = np.random.default_rng(seed)

    owner_subjects, X_owner, feat_owner = load_csv(owner_path)
    cmu_subjects, X_cmu, feat_cmu = load_csv(cmu_path)

    if feat_owner != feat_cmu:
        raise ValueError("Niezgodne kolumny cech miedzy owner a CMU.")

    # Intruzi: probkujemy rownomiernie po kazdym uzytkowniku CMU.
    impostor_rows = []
    for subj in np.unique(cmu_subjects):
        idx = np.where(cmu_subjects == subj)[0]
        take = min(impostor_per_user, len(idx))
        chosen = rng.choice(idx, size=take, replace=False)
        impostor_rows.append(X_cmu[chosen])
    X_imp = np.vstack(impostor_rows)

    X = np.vstack([X_owner, X_imp])
    y = np.concatenate([
        np.ones(len(X_owner), dtype=np.float64),
        np.zeros(len(X_imp), dtype=np.float64),
    ])

    info = {
        "n_owner": int(len(X_owner)),
        "n_impostor": int(len(X_imp)),
        "n_impostor_users": int(len(np.unique(cmu_subjects))),
        "impostor_per_user": int(impostor_per_user),
        "n_features": X.shape[1],
    }
    return X, y, feat_owner, info


def stratified_split(X, y, test_ratio=0.3, seed=42):
    """Stratyfikowany podzial train/test (zachowuje proporcje klas)."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_ratio))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def zscore_fit(X):
    """Liczy srednia i odchylenie standardowe (na zbiorze treningowym)."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0  # ochrona przed dzieleniem przez zero
    return mean, std


def zscore_transform(X, mean, std):
    return (X - mean) / std


def class_weights(y):
    """Wagi klas odwrotnie proporcjonalne do licznosci (dla BCE)."""
    n = len(y)
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    w_pos = n / (2.0 * n_pos) if n_pos > 0 else 1.0
    w_neg = n / (2.0 * n_neg) if n_neg > 0 else 1.0
    return {"pos": w_pos, "neg": w_neg}


def prepare_data(owner_path=OWNER_PATH, cmu_path=CMU_PATH,
                 impostor_per_user=5, test_ratio=0.3, seed=42):
    """Pelny pipeline: zwraca slownik z gotowymi danymi do treningu."""
    X, y, feat_names, info = build_dataset(
        owner_path, cmu_path, impostor_per_user=impostor_per_user, seed=seed
    )
    X_tr, y_tr, X_te, y_te = stratified_split(X, y, test_ratio=test_ratio, seed=seed)

    mean, std = zscore_fit(X_tr)
    X_tr = zscore_transform(X_tr, mean, std)
    X_te = zscore_transform(X_te, mean, std)

    return {
        "X_train": X_tr,
        "y_train": y_tr.reshape(-1, 1),
        "X_test": X_te,
        "y_test": y_te.reshape(-1, 1),
        "mean": mean,
        "std": std,
        "feature_names": feat_names,
        "class_weights": class_weights(y_tr),
        "info": info,
    }


def _summary():
    data = prepare_data()
    info = data["info"]
    print("=== Podsumowanie zbioru danych ===")
    print("Cech (features):           {}".format(info["n_features"]))
    print("Probek wlasciciela (1):    {}".format(info["n_owner"]))
    print("Probek intruzow (0):       {}  ({} userow x {})".format(
        info["n_impostor"], info["n_impostor_users"], info["impostor_per_user"]))
    print("-")
    print("X_train: {}   y_train pos/neg: {}/{}".format(
        data["X_train"].shape,
        int(data["y_train"].sum()),
        int((data["y_train"] == 0).sum())))
    print("X_test:  {}   y_test  pos/neg: {}/{}".format(
        data["X_test"].shape,
        int(data["y_test"].sum()),
        int((data["y_test"] == 0).sum())))
    print("Wagi klas: {}".format(data["class_weights"]))


if __name__ == "__main__":
    _summary()
