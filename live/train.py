"""
Faza 2 / krok 4 - Trening jednoklasowego detektora (autoenkoder) na profilu wlasciciela.

Pipeline:
  1. wczytanie data/owner_freetext.csv (zdarzenia pogrupowane wg sesji),
  2. budowa okien cech (features.sliding_windows) osobno dla kazdej sesji,
  3. podzial na train/val (oba zawieraja TYLKO dane wlasciciela),
  4. normalizacja z-score (mean/std liczone na train),
  5. trening autoenkodera (MSE),
  6. dobor progu jako percentyla bledu rekonstrukcji na zbiorze walidacyjnym,
  7. zapis modelu + mean/std + prog do live/owner_model.npz,
  8. wykres zbieznosci do results/live_convergence.png.

Uruchomienie (studia_ai_env):
    "C:\\...\\studia_ai_env\\Scripts\\python.exe" live/train.py
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import sliding_windows, WINDOW_SIZE, N_FEATURES, FEATURE_NAMES
from autoencoder import Autoencoder, select_threshold

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "data"))
_RESULTS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "results"))
OWNER_CSV = os.path.join(_DATA_DIR, "owner_freetext.csv")
MODEL_PATH = os.path.join(_THIS_DIR, "owner_model.npz")

# Hiperparametry
ENCODER_LAYERS = (10, 4)
LR = 0.01
EPOCHS = 400
BATCH_SIZE = 32
VAL_RATIO = 0.2
THRESHOLD_PERCENTILE = 98.0
SEED = 42


def load_events_by_session(path):
    """Wczytuje CSV i grupuje zdarzenia wg sesji (zachowuje kolejnosc pisania)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Brak {}. Najpierw zbierz dane: live/collect_freetext.py".format(path))

    sessions = {}
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row["session"]
            sessions.setdefault(sid, []).append({
                "category": row["category"],
                "t_down": float(row["t_down"]),
                "t_up": float(row["t_up"]),
            })
    return sessions


def build_feature_matrix(sessions):
    """Buduje macierz cech ze wszystkich sesji (okna nie przekraczaja sesji)."""
    rows = []
    for sid, events in sessions.items():
        w = sliding_windows(events, window_size=WINDOW_SIZE)
        if len(w):
            rows.append(w)
    if not rows:
        return np.empty((0, N_FEATURES))
    return np.vstack(rows)


def main():
    sessions = load_events_by_session(OWNER_CSV)
    X = build_feature_matrix(sessions)
    print("Sesje: {}   Okien cech: {}   Cech: {}".format(
        len(sessions), X.shape[0], X.shape[1] if X.size else 0))

    if X.shape[0] < 30:
        print("UWAGA: bardzo malo okien ({}). Zbierz wiecej danych dla lepszego modelu.".format(X.shape[0]))
    if X.shape[0] < 5:
        print("Za malo danych do treningu. Przerywam.")
        return

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(X.shape[0])
    X = X[perm]
    n_val = max(1, int(round(X.shape[0] * VAL_RATIO)))
    X_val = X[:n_val]
    X_tr = X[n_val:]

    # Normalizacja (z-score) na podstawie zbioru treningowego
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std == 0] = 1.0
    X_tr_n = (X_tr - mean) / std
    X_val_n = (X_val - mean) / std

    ae = Autoencoder(input_dim=N_FEATURES, encoder_layers=ENCODER_LAYERS, lr=LR, seed=SEED)
    history = ae.fit(X_tr_n, epochs=EPOCHS, batch_size=BATCH_SIZE,
                     X_val=X_val_n, verbose=True)

    # Prog na podstawie bledow rekonstrukcji zbioru walidacyjnego wlasciciela
    val_err = ae.reconstruction_error(X_val_n)
    threshold = select_threshold(val_err, THRESHOLD_PERCENTILE)

    print("\nBlad rekonstrukcji (val): mean={:.4f} max={:.4f}".format(
        float(val_err.mean()), float(val_err.max())))
    print("Prog ({}. percentyl): {:.4f}".format(int(THRESHOLD_PERCENTILE), threshold))

    ae.save(MODEL_PATH, extra={"mean": mean, "std": std,
                               "threshold": threshold,
                               "window_size": WINDOW_SIZE})
    print("Zapisano model -> {}".format(MODEL_PATH))

    # Wykres zbieznosci
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(history["loss"], label="train MSE")
    if history.get("val_loss"):
        plt.plot(history["val_loss"], label="val MSE")
    plt.xlabel("Epoka")
    plt.ylabel("Blad rekonstrukcji (MSE)")
    plt.title("Autoenkoder - zbieznosc (detektor free-text)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    p = os.path.join(_RESULTS_DIR, "live_convergence.png")
    plt.tight_layout()
    plt.savefig(p, dpi=130)
    plt.close()
    print("Zapisano wykres -> {}".format(p))


if __name__ == "__main__":
    main()
