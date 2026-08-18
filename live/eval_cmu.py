# -*- coding: utf-8 -*-
"""
Faza 2 / raport - Ewaluacja metody (autoenkoder jednoklasowy) na benchmarku CMU.

To NIE jest detektor dzialajacy na zywo (tamten uczy sie free-text profilu Luizy).
Tutaj walidujemy SAMA METODE jednoklasowa na uznanym benchmarku, zeby miec twarde
liczby do raportu, porownywalne z literatura (Killourhy & Maxion, DSN 2009).

Protokol (klasyczny, per-user):
  Dla kazdego z 51 uzytkownikow jako "genuine":
    - trening autoenkodera na pierwszych TRAIN_REPS probkach uzytkownika,
    - prog z bledu rekonstrukcji na probkach treningowych,
    - test genuine: pozostale probki tego uzytkownika  -> FRR,
    - test impostor: pierwsze IMPOSTOR_REPS probek KAZDEGO innego uzytkownika -> FAR,
    - EER liczony przez przemiatanie progu.
  Wynik: srednie EER/FAR/FRR po wszystkich uzytkownikach.

Cechy: 31 oryginalnych kolumn CMU (H.*, DD.*, UD.*).

Uruchomienie:
    "...\\studia_ai_env\\Scripts\\python.exe" live/eval_cmu.py
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from autoencoder import Autoencoder

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "data"))
_RESULTS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "results"))
CMU_PATH = os.path.join(_DATA_DIR, "DSL-StrongPasswordData.csv")

META_COLS = 3  # subject, sessionIndex, rep

# Parametry protokolu
TRAIN_REPS = 200       # ile pierwszych probek genuine do treningu
IMPOSTOR_REPS = 5      # ile pierwszych probek kazdego obcego uzytkownika (impostor)
ENCODER_LAYERS = (16, 8)
LR = 0.01
EPOCHS = 200
BATCH_SIZE = 32
SEED = 42


def load_cmu(path):
    """Zwraca (subjects[str], X[float n,31], feature_names)."""
    if not os.path.exists(path):
        raise FileNotFoundError("Brak pliku: {}".format(path))
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        feature_names = header[META_COLS:]
        subjects, rows = [], []
        for row in reader:
            if not row:
                continue
            subjects.append(row[0])
            rows.append([float(v) for v in row[META_COLS:]])
    return np.array(subjects), np.array(rows, dtype=np.float64), feature_names


def compute_eer(genuine_err, impostor_err):
    """Liczy EER przez przemiatanie progu.

    genuine_err  - bledy probek genuine (powinny byc male)
    impostor_err - bledy probek impostor (powinny byc duze)
    Zwraca (eer, thr_at_eer).
    """
    thresholds = np.unique(np.concatenate([genuine_err, impostor_err]))
    best_eer, best_thr = 1.0, thresholds[0]
    best_gap = np.inf
    for t in thresholds:
        frr = float(np.mean(genuine_err > t))    # genuine odrzucony
        far = float(np.mean(impostor_err <= t))  # impostor zaakceptowany
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_eer = (far + frr) / 2.0
            best_thr = t
    return best_eer, best_thr


def evaluate_subject(X_gen, X_imp, rng):
    """Trenuje AE na genuine i zwraca (eer, frr_at_p95, far_at_p95)."""
    X_train = X_gen[:TRAIN_REPS]
    X_gen_test = X_gen[TRAIN_REPS:]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    Xtr = (X_train - mean) / std
    Xgt = (X_gen_test - mean) / std
    Xim = (X_imp - mean) / std

    ae = Autoencoder(input_dim=Xtr.shape[1], encoder_layers=ENCODER_LAYERS,
                     lr=LR, seed=SEED)
    ae.fit(Xtr, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=False)

    train_err = ae.reconstruction_error(Xtr)
    gen_err = ae.reconstruction_error(Xgt)
    imp_err = ae.reconstruction_error(Xim)

    eer, _ = compute_eer(gen_err, imp_err)

    # Punkt pracy: prog = 95. percentyl bledu treningowego
    thr = float(np.percentile(train_err, 95.0))
    frr = float(np.mean(gen_err > thr))
    far = float(np.mean(imp_err <= thr))
    return eer, frr, far, gen_err, imp_err


def main():
    subjects, X, feat = load_cmu(CMU_PATH)
    uniq = np.unique(subjects)
    print("Benchmark CMU: {} uzytkownikow, {} probek, {} cech".format(
        len(uniq), X.shape[0], X.shape[1]))
    print("Protokol: train={} genuine, impostor={} probek/obcego\n".format(
        TRAIN_REPS, IMPOSTOR_REPS))

    rng = np.random.default_rng(SEED)
    eers, frrs, fars = [], [], []
    example = None

    for i, subj in enumerate(uniq):
        gen_idx = np.where(subjects == subj)[0]
        X_gen = X[gen_idx]

        imp_rows = []
        for other in uniq:
            if other == subj:
                continue
            oidx = np.where(subjects == other)[0][:IMPOSTOR_REPS]
            imp_rows.append(X[oidx])
        X_imp = np.vstack(imp_rows)

        eer, frr, far, gen_err, imp_err = evaluate_subject(X_gen, X_imp, rng)
        eers.append(eer)
        frrs.append(frr)
        fars.append(far)
        if example is None:
            example = (subj, gen_err, imp_err)

        if (i + 1) % 10 == 0 or i == len(uniq) - 1:
            print("  {}/{} uzytkownikow przetworzonych  (biezace srednie EER={:.4f})".format(
                i + 1, len(uniq), float(np.mean(eers))))

    eers = np.array(eers)
    frrs = np.array(frrs)
    fars = np.array(fars)

    print("\n=== WYNIKI (srednia +/- std po {} uzytkownikach) ===".format(len(uniq)))
    print("EER:  {:.4f} +/- {:.4f}".format(eers.mean(), eers.std()))
    print("Przy progu = 95. percentyl bledu treningowego:")
    print("  FRR (odrzuceni wlasciciele): {:.4f} +/- {:.4f}".format(frrs.mean(), frrs.std()))
    print("  FAR (przepuszczeni intruzi): {:.4f} +/- {:.4f}".format(fars.mean(), fars.std()))

    # Wykresy do raportu
    os.makedirs(_RESULTS_DIR, exist_ok=True)

    # 1) Histogram EER po uzytkownikach
    plt.figure(figsize=(7, 4.5))
    plt.hist(eers, bins=20, color="#4c72b0", edgecolor="white")
    plt.axvline(eers.mean(), color="red", linestyle="--",
                label="srednia EER = {:.3f}".format(eers.mean()))
    plt.xlabel("EER (per uzytkownik)")
    plt.ylabel("Liczba uzytkownikow")
    plt.title("Autoenkoder jednoklasowy na CMU - rozklad EER")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(_RESULTS_DIR, "cmu_eer_hist.png")
    plt.savefig(p1, dpi=130)
    plt.close()

    # 2) Rozklad bledu: genuine vs impostor (przyklad)
    subj, gen_err, imp_err = example
    plt.figure(figsize=(7, 4.5))
    plt.hist(gen_err, bins=30, alpha=0.6, label="genuine", color="#55a868")
    plt.hist(imp_err, bins=30, alpha=0.6, label="impostor", color="#c44e52")
    plt.xlabel("Blad rekonstrukcji")
    plt.ylabel("Liczba probek")
    plt.title("Rozklad bledu rekonstrukcji - uzytkownik {}".format(subj))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    p2 = os.path.join(_RESULTS_DIR, "cmu_error_dist.png")
    plt.savefig(p2, dpi=130)
    plt.close()

    print("\nZapisano wykresy:")
    print("  {}".format(p1))
    print("  {}".format(p2))


if __name__ == "__main__":
    main()
