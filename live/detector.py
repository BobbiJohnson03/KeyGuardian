# -*- coding: utf-8 -*-
"""
Faza 2 / krok 5 - Detektor na zywo: czy pisze wlasciciel, czy intruz?

Dziala w tle (pynput), utrzymuje przesuwne okno ostatnich klawiszy, liczy cechy
i blad rekonstrukcji autoenkodera. Gdy kilka kolejnych okien wyglada "nie jak
wlasciciel" (wygladzanie decyzji ogranicza falszywe alarmy), pokazuje alert.

PRYWATNOSC: dane klawiszy przetwarzane sa wylacznie w pamieci (czasy + kategoria),
nic nie jest zapisywane na dysk.

Uruchomienie (studia_ai_env):
    "C:\\...\\studia_ai_env\\Scripts\\python.exe" live/detector.py
"""

import os
import threading
import time
import tkinter as tk
from collections import deque

import numpy as np
from pynput import keyboard

from features import compute_window_features, categorize_key
from autoencoder import Autoencoder

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_THIS_DIR, "owner_model.npz")

# Parametry decyzji
SMOOTH_K = 6          # ile kolejnych okien bierzemy pod uwage
ALARM_RATIO = 0.7     # jaki odsetek okien musi byc "intruz", by wlaczyc alarm
COOLDOWN_SEC = 8.0    # po alarmie - przerwa zanim moze sie pojawic ponownie

ALERT_MESSAGE = "Halo Halo! Ty chyba nie jesteś Luiza?? :D CWANIACZKU"

# ---------------------------------------------------------------------------
# Wczytanie modelu
# ---------------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise SystemExit("Brak modelu {}. Najpierw uruchom live/train.py".format(MODEL_PATH))

_model, _extra = Autoencoder.load(MODEL_PATH)
_MEAN = _extra["mean"]
_STD = _extra["std"]
_THRESHOLD = float(_extra["threshold"])
_WINDOW = int(_extra["window_size"])

# Stan wspoldzielony
_events = deque(maxlen=_WINDOW)
_pending = {}
_decisions = deque(maxlen=SMOOTH_K)
_lock = threading.Lock()
_trigger = threading.Event()
_cooldown_until = 0.0


def _category(key):
    if key == keyboard.Key.space:
        return "space"
    if key in (keyboard.Key.backspace, keyboard.Key.delete):
        return "backspace"
    if isinstance(key, keyboard.KeyCode) and key.char is not None:
        return "char"
    return "other"


def on_press(key):
    cat = _category(key)
    if cat == "other" or key in _pending:
        return
    _pending[key] = (cat, time.perf_counter())


def on_release(key):
    global _cooldown_until
    if key not in _pending:
        return
    cat, t_down = _pending.pop(key)
    _events.append({"category": cat, "t_down": t_down, "t_up": time.perf_counter()})

    if len(_events) < _WINDOW:
        return

    feats = compute_window_features(list(_events))
    if feats is None:
        return
    x = (feats - _MEAN) / _STD
    err = float(_model.reconstruction_error(x.reshape(1, -1))[0])
    is_intruder = err > _THRESHOLD
    _decisions.append(is_intruder)

    print("  err={:.4f}  prog={:.4f}  -> {}".format(
        err, _THRESHOLD, "INTRUZ" if is_intruder else "ok"))

    if (len(_decisions) == SMOOTH_K
            and (sum(_decisions) / SMOOTH_K) >= ALARM_RATIO
            and time.perf_counter() >= _cooldown_until):
        _trigger.set()
        _cooldown_until = time.perf_counter() + COOLDOWN_SEC
        _decisions.clear()


# ---------------------------------------------------------------------------
# Interfejs (alert) - tkinter w watku glownym
# ---------------------------------------------------------------------------
class DetectorUI:
    def __init__(self, root):
        self.root = root
        root.title("Strażnik klawiatury")
        root.geometry("420x160")
        self.status = tk.Label(root, text="Monitoruję... pisz normalnie.",
                               font=("Consolas", 12), justify="center")
        self.status.pack(expand=True)
        hint = tk.Label(root, text="(okno mozna zminimalizowac; Ctrl+C w terminalu konczy)",
                        font=("Consolas", 8), fg="#888")
        hint.pack(side="bottom", pady=6)
        self._poll()

    def _poll(self):
        if _trigger.is_set():
            _trigger.clear()
            self.show_alert()
        self.root.after(120, self._poll)

    def show_alert(self):
        win = tk.Toplevel(self.root)
        win.attributes("-fullscreen", True)
        win.configure(bg="#7d0000")
        win.attributes("-topmost", True)

        frame = tk.Frame(win, bg="#7d0000")
        frame.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(frame, text=ALERT_MESSAGE, font=("Segoe UI", 34, "bold"),
                 fg="white", bg="#7d0000", wraplength=1000, justify="center").pack(pady=20)
        tk.Button(frame, text="To ja! Zamknij", font=("Segoe UI", 16),
                  command=win.destroy).pack(pady=10)

        win.bind("<Escape>", lambda e: win.destroy())


def main():
    print("=== Detektor na zywo ===")
    print("Prog bledu: {:.4f}   okno: {} klawiszy   wygladzanie: {}/{}".format(
        _THRESHOLD, _WINDOW, ALARM_RATIO, SMOOTH_K))
    print("Pisz normalnie. Ctrl+C w terminalu konczy.\n")

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    root = tk.Tk()
    DetectorUI(root)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()


if __name__ == "__main__":
    main()
