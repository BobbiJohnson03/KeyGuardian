"""
Krok 3 - Ewaluacja i wizualizacja.

Metryki biometryczne (Accuracy, FAR, FRR, EER, macierz pomylek) oraz wykresy
zapisywane do katalogu results/:
  - krzywa zbieznosci straty (loss) train/val,
  - krzywa accuracy train/val,
  - krzywa ROC z polem AUC,
  - krzywa FAR/FRR vs prog decyzyjny z zaznaczonym EER.

Konwencja klas: 1 = wlasciciel (genuine), 0 = intruz (impostor).
  FAR = odsetek intruzow blednie ZAAKCEPTOWANYCH (predykcja 1 dla klasy 0)
  FRR = odsetek wlascicieli blednie ODRZUCONYCH (predykcja 0 dla klasy 1)

Zaleznosci: numpy + matplotlib.

Szybki test (trenuje model i generuje wykresy):
    python src/eval.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")  # zapis do plikow bez okna GUI
import matplotlib.pyplot as plt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "results"))


# ---------------------------------------------------------------------------
# Metryki
# ---------------------------------------------------------------------------
def confusion_counts(y_true, y_pred):
    """Zwraca (TP, TN, FP, FN)."""
    y_true = y_true.reshape(-1).astype(int)
    y_pred = y_pred.reshape(-1).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return tp, tn, fp, fn


def accuracy(y_true, y_pred):
    y_true = y_true.reshape(-1).astype(int)
    y_pred = y_pred.reshape(-1).astype(int)
    return float(np.mean(y_true == y_pred))


def far_frr(y_true, y_pred):
    """FAR i FRR dla zadanych predykcji binarnych."""
    tp, tn, fp, fn = confusion_counts(y_true, y_pred)
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # intruzi zaakceptowani
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # wlasciciele odrzuceni
    return far, frr


def compute_metrics(y_true, proba, threshold=0.5):
    """Slownik z metrykami dla zadanego progu decyzyjnego."""
    y_pred = (proba.reshape(-1) >= threshold).astype(int)
    tp, tn, fp, fn = confusion_counts(y_true, y_pred)
    far, frr = far_frr(y_true, y_pred)
    return {
        "threshold": threshold,
        "accuracy": accuracy(y_true, y_pred),
        "FAR": far,
        "FRR": frr,
        "confusion": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
    }


def far_frr_curve(y_true, proba, thresholds):
    """Liczy FAR i FRR dla siatki progow."""
    fars, frrs = [], []
    proba = proba.reshape(-1)
    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        far, frr = far_frr(y_true, y_pred)
        fars.append(far)
        frrs.append(frr)
    return np.array(fars), np.array(frrs)


def compute_eer(y_true, proba, n_steps=500):
    """Equal Error Rate: prog, gdzie FAR ~= FRR.

    Zwraca (eer, threshold).
    """
    thresholds = np.linspace(0.0, 1.0, n_steps)
    fars, frrs = far_frr_curve(y_true, proba, thresholds)
    diff = np.abs(fars - frrs)
    idx = int(np.argmin(diff))
    eer = (fars[idx] + frrs[idx]) / 2.0
    return float(eer), float(thresholds[idx])


def roc_curve(y_true, proba, n_steps=500):
    """Krzywa ROC dla detekcji wlasciciela.

    Zwraca (fpr, tpr, thresholds). fpr = FAR, tpr = 1 - FRR.
    """
    thresholds = np.linspace(1.0, 0.0, n_steps)
    fars, frrs = far_frr_curve(y_true, proba, thresholds)
    fpr = fars
    tpr = 1.0 - frrs
    return fpr, tpr, thresholds


def roc_auc(fpr, tpr):
    """Pole pod krzywa ROC (metoda trapezow). fpr musi byc rosnace."""
    order = np.argsort(fpr)
    # np.trapz (numpy<2) zostalo zastapione przez np.trapezoid (numpy>=2)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(tpr[order], fpr[order]))


# ---------------------------------------------------------------------------
# Wykresy
# ---------------------------------------------------------------------------
def _ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_convergence(history, filename="convergence_loss.png", title_suffix=""):
    _ensure_results_dir()
    plt.figure(figsize=(7, 4.5))
    plt.plot(history["loss"], label="train loss")
    if history.get("val_loss"):
        plt.plot(history["val_loss"], label="val loss")
    plt.xlabel("Epoka")
    plt.ylabel("Strata (BCE)")
    plt.title("Krzywa zbieznosci - strata" + title_suffix)
    plt.legend()
    plt.grid(True, alpha=0.3)
    path = os.path.join(RESULTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    return path


def plot_accuracy(history, filename="convergence_acc.png", title_suffix=""):
    _ensure_results_dir()
    plt.figure(figsize=(7, 4.5))
    plt.plot(history["acc"], label="train acc")
    if history.get("val_acc"):
        plt.plot(history["val_acc"], label="val acc")
    plt.xlabel("Epoka")
    plt.ylabel("Accuracy")
    plt.title("Krzywa accuracy" + title_suffix)
    plt.legend()
    plt.grid(True, alpha=0.3)
    path = os.path.join(RESULTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    return path


def plot_roc(fpr, tpr, auc, filename="roc.png", title_suffix=""):
    _ensure_results_dir()
    plt.figure(figsize=(5.5, 5.5))
    plt.plot(fpr, tpr, label="ROC (AUC = {:.3f})".format(auc))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="losowy klasyfikator")
    plt.xlabel("FAR (False Acceptance Rate)")
    plt.ylabel("1 - FRR (True Acceptance Rate)")
    plt.title("Krzywa ROC" + title_suffix)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    path = os.path.join(RESULTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    return path


def plot_far_frr(y_true, proba, eer=None, eer_thr=None,
                 filename="far_frr.png", title_suffix=""):
    _ensure_results_dir()
    thresholds = np.linspace(0.0, 1.0, 500)
    fars, frrs = far_frr_curve(y_true, proba, thresholds)
    plt.figure(figsize=(7, 4.5))
    plt.plot(thresholds, fars, label="FAR")
    plt.plot(thresholds, frrs, label="FRR")
    if eer is not None and eer_thr is not None:
        plt.axvline(eer_thr, color="red", linestyle="--", alpha=0.7,
                    label="EER = {:.3f} (prog {:.2f})".format(eer, eer_thr))
    plt.xlabel("Prog decyzyjny")
    plt.ylabel("Wskaznik bledu")
    plt.title("FAR / FRR vs prog decyzyjny" + title_suffix)
    plt.legend()
    plt.grid(True, alpha=0.3)
    path = os.path.join(RESULTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    return path


def plot_confusion(y_true, y_pred, filename="confusion.png", title_suffix=""):
    _ensure_results_dir()
    tp, tn, fp, fn = confusion_counts(y_true, y_pred)
    mat = np.array([[tn, fp], [fn, tp]])
    plt.figure(figsize=(4.8, 4.4))
    plt.imshow(mat, cmap="Blues")
    labels = ["Intruz (0)", "Wlasciciel (1)"]
    plt.xticks([0, 1], labels)
    plt.yticks([0, 1], labels)
    plt.xlabel("Predykcja")
    plt.ylabel("Rzeczywista")
    plt.title("Macierz pomylek" + title_suffix)
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(mat[i, j]), ha="center", va="center",
                     color="black", fontsize=14)
    path = os.path.join(RESULTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    return path


def _self_test():
    from data import prepare_data
    from mlp import MLP

    data = prepare_data()
    net = MLP(input_dim=data["X_train"].shape[1], hidden_layers=[16], lr=0.01)
    hist = net.fit(
        data["X_train"], data["y_train"],
        epochs=200, batch_size=32,
        class_weights=data["class_weights"],
        X_val=data["X_test"], y_val=data["y_test"],
    )

    proba = net.predict_proba(data["X_test"])
    y_test = data["y_test"]

    m = compute_metrics(y_test, proba, threshold=0.5)
    eer, eer_thr = compute_eer(y_test, proba)
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc(fpr, tpr)

    print("=== Metryki (prog 0.5) ===")
    print("Accuracy: {:.4f}".format(m["accuracy"]))
    print("FAR:      {:.4f}".format(m["FAR"]))
    print("FRR:      {:.4f}".format(m["FRR"]))
    print("EER:      {:.4f}  (prog {:.3f})".format(eer, eer_thr))
    print("AUC:      {:.4f}".format(auc))
    print("Confusion:", m["confusion"])

    paths = [
        plot_convergence(hist),
        plot_accuracy(hist),
        plot_roc(fpr, tpr, auc),
        plot_far_frr(y_test, proba, eer, eer_thr),
        plot_confusion(y_test, (proba >= 0.5).astype(int)),
    ]
    print("-")
    print("Zapisano wykresy:")
    for p in paths:
        print("  " + p)


if __name__ == "__main__":
    _self_test()
