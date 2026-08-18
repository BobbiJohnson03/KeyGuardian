"""
Krok 4 - Eksperymenty: porownanie >= 3 konfiguracji parametrow.

Konfiguracje (wplyw architektury vs wspolczynnika uczenia):
  C1_base    : 1 warstwa ukryta [16],    LR = 0.01
  C2_deep    : 2 warstwy ukryte [32, 16], LR = 0.01
  C3_slowLR  : 1 warstwa ukryta [16],    LR = 0.001

Kazda konfiguracja jest trenowana wielokrotnie (rozne ziarna losowe -> inny
podzial train/test i inicjalizacja), a wyniki sa usredniane (mean +/- std),
co wzmacnia wnioski statystyczne (mniejsza zaleznosc od jednego losowania).

Wyniki:
  results/comparison.csv             - tabela porownawcza (mean +/- std)
  results/comparison_convergence.png - krzywe straty 3 konfiguracji
  results/comparison_roc.png         - krzywe ROC 3 konfiguracji

Uruchomienie (interpreter ze studia_ai_env, bo uzywa matplotlib):
    "C:\\Users\\luiza\\Studia\\magisterka\\semestr1\\studia_ai_env\\Scripts\\python.exe" src/experiments.py
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import prepare_data
from mlp import MLP
from eval import compute_metrics, compute_eer, roc_curve, roc_auc, RESULTS_DIR

# ---------------------------------------------------------------------------
# Konfiguracja eksperymentow
# ---------------------------------------------------------------------------
CONFIGS = [
    {"name": "C1_base",   "hidden": [16],     "lr": 0.01},
    {"name": "C2_deep",   "hidden": [32, 16], "lr": 0.01},
    {"name": "C3_slowLR", "hidden": [16],     "lr": 0.001},
]
EPOCHS = 200
BATCH_SIZE = 32
SEEDS = [42, 7, 123, 2024, 99]  # usrednianie po wielu losowaniach


def run_single(cfg, seed):
    """Trenuje jedna konfiguracje dla jednego ziarna. Zwraca slownik wynikow."""
    data = prepare_data(seed=seed)
    net = MLP(
        input_dim=data["X_train"].shape[1],
        hidden_layers=cfg["hidden"],
        lr=cfg["lr"],
        seed=seed,
    )
    history = net.fit(
        data["X_train"], data["y_train"],
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        class_weights=data["class_weights"],
        X_val=data["X_test"], y_val=data["y_test"],
    )
    proba = net.predict_proba(data["X_test"])
    y_test = data["y_test"]

    m = compute_metrics(y_test, proba, threshold=0.5)
    eer, _ = compute_eer(y_test, proba)
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc(fpr, tpr)

    return {
        "history": history,
        "proba": proba,
        "y_test": y_test,
        "acc": m["accuracy"],
        "far": m["FAR"],
        "frr": m["FRR"],
        "eer": eer,
        "auc": auc,
    }


def aggregate(cfg):
    """Uruchamia konfiguracje dla wszystkich ziaren i usrednia metryki."""
    accs, fars, frrs, eers, aucs = [], [], [], [], []
    for seed in SEEDS:
        r = run_single(cfg, seed)
        accs.append(r["acc"])
        fars.append(r["far"])
        frrs.append(r["frr"])
        eers.append(r["eer"])
        aucs.append(r["auc"])

    def ms(arr):
        return float(np.mean(arr)), float(np.std(arr))

    return {
        "name": cfg["name"],
        "hidden": cfg["hidden"],
        "lr": cfg["lr"],
        "acc": ms(accs),
        "far": ms(fars),
        "frr": ms(frrs),
        "eer": ms(eers),
        "auc": ms(aucs),
    }


def save_comparison_csv(rows, path):
    header = ["config", "hidden", "lr",
              "acc_mean", "acc_std", "far_mean", "far_std",
              "frr_mean", "frr_std", "eer_mean", "eer_std",
              "auc_mean", "auc_std"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([
                r["name"], str(r["hidden"]), r["lr"],
                "{:.4f}".format(r["acc"][0]), "{:.4f}".format(r["acc"][1]),
                "{:.4f}".format(r["far"][0]), "{:.4f}".format(r["far"][1]),
                "{:.4f}".format(r["frr"][0]), "{:.4f}".format(r["frr"][1]),
                "{:.4f}".format(r["eer"][0]), "{:.4f}".format(r["eer"][1]),
                "{:.4f}".format(r["auc"][0]), "{:.4f}".format(r["auc"][1]),
            ])


def print_table(rows):
    print("\n=== Tabela porownawcza (mean +/- std po {} ziarnach) ===".format(len(SEEDS)))
    head = "{:<10} {:<10} {:<7} {:<16} {:<16} {:<16} {:<16}".format(
        "config", "hidden", "lr", "accuracy", "FAR", "FRR", "EER")
    print(head)
    print("-" * len(head))
    for r in rows:
        print("{:<10} {:<10} {:<7} {:<16} {:<16} {:<16} {:<16}".format(
            r["name"], str(r["hidden"]), r["lr"],
            "{:.3f}+/-{:.3f}".format(*r["acc"]),
            "{:.3f}+/-{:.3f}".format(*r["far"]),
            "{:.3f}+/-{:.3f}".format(*r["frr"]),
            "{:.3f}+/-{:.3f}".format(*r["eer"]),
        ))


def plot_combined(reps):
    """Wspolne wykresy zbieznosci i ROC dla reprezentatywnego ziarna."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Krzywe straty (val loss)
    plt.figure(figsize=(7.5, 4.8))
    for name, r in reps.items():
        plt.plot(r["history"]["val_loss"], label=name)
    plt.xlabel("Epoka")
    plt.ylabel("Strata walidacyjna (BCE)")
    plt.title("Porownanie zbieznosci - val loss (seed {})".format(SEEDS[0]))
    plt.legend()
    plt.grid(True, alpha=0.3)
    p1 = os.path.join(RESULTS_DIR, "comparison_convergence.png")
    plt.tight_layout()
    plt.savefig(p1, dpi=130)
    plt.close()

    # Krzywe ROC
    plt.figure(figsize=(6, 6))
    for name, r in reps.items():
        fpr, tpr, _ = roc_curve(r["y_test"], r["proba"])
        auc = roc_auc(fpr, tpr)
        plt.plot(fpr, tpr, label="{} (AUC={:.3f})".format(name, auc))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="losowy")
    plt.xlabel("FAR")
    plt.ylabel("1 - FRR")
    plt.title("Porownanie ROC (seed {})".format(SEEDS[0]))
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    p2 = os.path.join(RESULTS_DIR, "comparison_roc.png")
    plt.tight_layout()
    plt.savefig(p2, dpi=130)
    plt.close()

    return [p1, p2]


def main():
    rows = []
    reps = {}  # reprezentatywny przebieg (pierwsze ziarno) do wykresow
    for cfg in CONFIGS:
        print("Trenuje konfiguracje: {} (hidden={}, lr={}) ...".format(
            cfg["name"], cfg["hidden"], cfg["lr"]))
        reps[cfg["name"]] = run_single(cfg, SEEDS[0])
        rows.append(aggregate(cfg))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "comparison.csv")
    save_comparison_csv(rows, csv_path)
    plot_paths = plot_combined(reps)

    print_table(rows)
    print("\nZapisano:")
    print("  " + csv_path)
    for p in plot_paths:
        print("  " + p)


if __name__ == "__main__":
    main()
