# -*- coding: utf-8 -*-
"""
Faza 2 - Ilosciowy test detektora free-text z prawdziwa osoba.

Dwa tryby:

1) NAGRYWANIE sesji testowej (innej osoby albo Twojej):
     python live/eval_intruder.py collect <etykieta>
   Zapisuje zdarzenia do data/test_<etykieta>.csv (jak collector, tylko
   czasy + kategoria, bez tresci).

2) EWALUACJA nagranej sesji wzgledem wytrenowanego modelu wlasciciela:
     python live/eval_intruder.py eval <plik.csv> [--label genuine|intruder]
   Liczy: % okien wykrytych jako intruz, sredni/median blad, oraz symuluje
   logike alarmu (SMOOTH_K / ALARM_RATIO) - ile alarmow i czas do 1. alarmu.

Idea metryk:
  - dla sesji INTRUZA chcemy wysoki % wykrytych okien i szybki alarm (to dobra detekcja),
  - dla sesji WLASCICIELA chcemy niski % (malo falszywych alarmow).
"""

import argparse
import csv
import os
import sys
import threading
import time
from collections import deque

import numpy as np

from features import sliding_windows, compute_window_features, WINDOW_SIZE
from autoencoder import Autoencoder

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "data"))
MODEL_PATH = os.path.join(_THIS_DIR, "owner_model.npz")

# Musza odpowiadac ustawieniom detektora na zywo
SMOOTH_K = 6
ALARM_RATIO = 0.7

CSV_HEADER = ["session", "category", "t_down", "t_up"]


# ---------------------------------------------------------------------------
# Tryb 1: nagrywanie
# ---------------------------------------------------------------------------
def collect(label, target_keys=1000):
    from pynput import keyboard

    out_path = os.path.join(_DATA_DIR, "test_{}.csv".format(label))
    events = []
    pending = {}
    lock = threading.Lock()

    def category(key):
        if key == keyboard.Key.space:
            return "space"
        if key in (keyboard.Key.backspace, keyboard.Key.delete):
            return "backspace"
        if isinstance(key, keyboard.KeyCode) and key.char is not None:
            return "char"
        return "other"

    def completed():
        return sum(1 for e in events if e["t_up"] is not None)

    def on_press(key):
        cat = category(key)
        if cat == "other" or key in pending:
            return
        with lock:
            events.append({"category": cat, "t_down": time.perf_counter(), "t_up": None})
            pending[key] = len(events) - 1

    def on_release(key):
        if key not in pending:
            return
        with lock:
            events[pending.pop(key)]["t_up"] = time.perf_counter()
        done = completed()
        if done % 100 == 0:
            print("  zebrano: {} / {}".format(done, target_keys))
        if done >= target_keys:
            return False

    print("=== Nagrywanie sesji testowej: '{}' ===".format(label))
    print("Pisz normalnie w innym oknie. Cel: {} klawiszy. Stop: Ctrl+C.\n".format(target_keys))
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    try:
        listener.join()
    except KeyboardInterrupt:
        listener.stop()

    done_events = [e for e in events if e["t_up"] is not None]
    os.makedirs(_DATA_DIR, exist_ok=True)
    sid = int(time.time())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for e in done_events:
            w.writerow([sid, e["category"], "{:.6f}".format(e["t_down"]),
                        "{:.6f}".format(e["t_up"])])
    print("\nZapisano {} zdarzen -> {}".format(len(done_events), out_path))
    print("Teraz ewaluuj:  python live/eval_intruder.py eval {}".format(out_path))


# ---------------------------------------------------------------------------
# Tryb 2: ewaluacja
# ---------------------------------------------------------------------------
def load_events(path):
    sessions = {}
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sessions.setdefault(row["session"], []).append({
                "category": row["category"],
                "t_down": float(row["t_down"]),
                "t_up": float(row["t_up"]),
            })
    return sessions


def simulate_alarms(decisions):
    """Symuluje logike detektora: alarm gdy >=ALARM_RATIO z SMOOTH_K okien = intruz.
    Zwraca (liczba_alarmow, indeks_pierwszego_alarmu lub None)."""
    buf = deque(maxlen=SMOOTH_K)
    alarms = 0
    first = None
    cooldown = 0
    for i, d in enumerate(decisions):
        buf.append(bool(d))
        if cooldown > 0:
            cooldown -= 1
            continue
        if len(buf) == SMOOTH_K and (sum(buf) / SMOOTH_K) >= ALARM_RATIO:
            alarms += 1
            if first is None:
                first = i
            buf.clear()
            cooldown = SMOOTH_K
    return alarms, first


def evaluate(path, label):
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("Brak modelu {}. Najpierw live/train.py".format(MODEL_PATH))
    model, extra = Autoencoder.load(MODEL_PATH)
    mean, std = extra["mean"], extra["std"]
    threshold = float(extra["threshold"])
    window = int(extra["window_size"])

    sessions = load_events(path)
    all_err = []
    all_dec = []
    for events in sessions.values():
        W = sliding_windows(events, window_size=window)
        if not len(W):
            continue
        Wn = (W - mean) / std
        err = model.reconstruction_error(Wn)
        all_err.append(err)
        all_dec.extend((err > threshold).astype(int).tolist())

    if not all_err:
        raise SystemExit("Za malo danych w {} (potrzeba >= {} klawiszy).".format(path, window))

    err = np.concatenate(all_err)
    flagged = float(np.mean(np.array(all_dec)))
    alarms, first = simulate_alarms(all_dec)

    print("=== Ewaluacja: {} (etykieta: {}) ===".format(os.path.basename(path), label))
    print("Prog modelu: {:.4f}   okno: {}   okien: {}".format(threshold, window, len(err)))
    print("Blad rekonstrukcji: mean={:.4f}  median={:.4f}  max={:.4f}".format(
        float(err.mean()), float(np.median(err)), float(err.max())))
    print("Okna oznaczone jako INTRUZ: {:.1f}%".format(flagged * 100))
    print("Symulacja alarmu (SMOOTH_K={}, ALARM_RATIO={}):".format(SMOOTH_K, ALARM_RATIO))
    print("  liczba alarmow: {}".format(alarms))
    if first is not None:
        print("  pierwszy alarm po {} oknach".format(first + 1))
    else:
        print("  brak alarmu w calej sesji")

    print("\nInterpretacja:")
    if label == "intruder":
        print("  Dobry wynik = WYSOKI % i szybki alarm (detekcja intruza).")
    elif label == "genuine":
        print("  Dobry wynik = NISKI % i brak alarmu (brak falszywych alarmow).")


def main():
    parser = argparse.ArgumentParser(description="Test detektora free-text")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect", help="nagraj sesje testowa")
    pc.add_argument("label", help="etykieta sesji, np. kasia / volkan / luiza")
    pc.add_argument("--keys", type=int, default=1000, help="ile klawiszy zebrac")

    pe = sub.add_parser("eval", help="ewaluuj nagrana sesje wzgledem modelu")
    pe.add_argument("path", help="sciezka do CSV z sesja")
    pe.add_argument("--label", choices=["genuine", "intruder", "unknown"],
                    default="intruder", help="czyja to sesja (do interpretacji)")

    args = parser.parse_args()
    if args.cmd == "collect":
        collect(args.label, target_keys=args.keys)
    elif args.cmd == "eval":
        evaluate(args.path, args.label)


if __name__ == "__main__":
    main()
