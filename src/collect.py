"""
Krok 1a - Narzedzie do zbierania wlasnych probek keystroke dynamics.

Wpisujesz haslo .tie5Roanl + Enter wielokrotnie. Program mierzy czasy
nacisniec/zwolnien klawiszy i ekstrahuje DOKLADNIE te same 31 cech co
benchmark CMU (H / DD / UD), zapisujac je do data/owner_samples.csv
w identycznym formacie kolumn.

Zaleznosci: tylko biblioteka standardowa (tkinter, csv, time) - bez frameworkow ML.

Uruchomienie:
    python src/collect.py
"""

import csv
import os
import time
import tkinter as tk

# ---------------------------------------------------------------------------
# Konfiguracja
# ---------------------------------------------------------------------------
PASSWORD = ".tie5Roanl"          # haslo wpisywane przez wlasciciela
TARGET_REPS = 50                 # ile poprawnych powtorzen chcemy zebrac
SUBJECT_ID = "owner"             # etykieta wlasciciela w pliku wyjsciowym

# Sekwencja keysym (tkinter) oczekiwana podczas pisania, z pominieciem Shift.
# Wielka litera 'R' powstaje przez Shift+r -> keysym 'R'.
EXPECTED_KEYSYMS = ["period", "t", "i", "e", "5", "R", "o", "a", "n", "l", "Return"]

# Mapowanie keysym -> nazwa tokenu uzywana w nazwach kolumn CMU.
KEYSYM_TO_TOKEN = {
    "period": "period",
    "t": "t",
    "i": "i",
    "e": "e",
    "5": "five",
    "R": "Shift.r",
    "o": "o",
    "a": "a",
    "n": "n",
    "l": "l",
    "Return": "Return",
}
SHIFT_KEYSYMS = {"Shift_L", "Shift_R"}

# Sciezka wyjsciowa (data/owner_samples.csv obok pliku CMU)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_THIS_DIR, "..", "data")
OUTPUT_PATH = os.path.normpath(os.path.join(_DATA_DIR, "owner_samples.csv"))


def build_feature_names():
    """Generuje 31 nazw cech w dokladnej kolejnosci CMU.

    Wzorzec: dla kazdego tokenu H.token, a nastepnie (jesli istnieje nastepny)
    DD.token.next oraz UD.token.next.
    """
    tokens = [KEYSYM_TO_TOKEN[k] for k in EXPECTED_KEYSYMS]
    names = []
    for idx, tok in enumerate(tokens):
        names.append("H.{}".format(tok))
        if idx < len(tokens) - 1:
            nxt = tokens[idx + 1]
            names.append("DD.{}.{}".format(tok, nxt))
            names.append("UD.{}.{}".format(tok, nxt))
    return names


FEATURE_NAMES = build_feature_names()
CSV_HEADER = ["subject", "sessionIndex", "rep"] + FEATURE_NAMES


def extract_features(events):
    """Przeksztalca surowe zdarzenia jednej proby w 31 cech.

    events: lista krotek (keysym, kind, t), gdzie kind in {'down','up'}.
    Zwraca: (lista_cech, None) gdy sukces albo (None, komunikat_bledu).
    """
    downs = [(ks, t) for (ks, kind, t) in events if kind == "down"]
    ups = [(ks, kind, t) for (ks, kind, t) in events if kind == "up"]

    # Glowna sekwencja nacisniec z pominieciem klawisza Shift.
    main_downs = [(ks, t) for (ks, t) in downs if ks not in SHIFT_KEYSYMS]
    main_keysyms = [ks for (ks, _) in main_downs]

    if main_keysyms != EXPECTED_KEYSYMS:
        return None, "Bledna sekwencja klawiszy (wpisz dokladnie '{}')".format(PASSWORD)

    def first_up_after(keysym, t_after):
        candidates = [t for (ks, kind, t) in ups if ks == keysym and t > t_after]
        return min(candidates) if candidates else None

    # Czasy down/up dla kazdego tokenu.
    token_down = []
    token_up = []
    for ks, t_down in main_downs:
        t_up = first_up_after(ks, t_down)
        if t_up is None:
            return None, "Brak zwolnienia klawisza '{}'".format(ks)
        token_down.append(t_down)
        token_up.append(t_up)

    # Token 'R' (indeks 5): w CMU 'Shift.r' obejmuje nacisniecie Shift.
    # down = nacisniecie Shift bezposrednio przed R, up = zwolnienie R.
    r_idx = EXPECTED_KEYSYMS.index("R")
    r_down_time = token_down[r_idx]
    shift_downs = [t for (ks, kind, t) in events
                   if kind == "down" and ks in SHIFT_KEYSYMS and t <= r_down_time]
    if not shift_downs:
        return None, "Wielka litera R musi byc napisana z Shift"
    token_down[r_idx] = max(shift_downs)  # Shift wcisniety tuz przed R

    # Budowa wektora cech w kolejnosci CMU.
    feats = []
    n = len(EXPECTED_KEYSYMS)
    for idx in range(n):
        feats.append(token_up[idx] - token_down[idx])           # H
        if idx < n - 1:
            feats.append(token_down[idx + 1] - token_down[idx])  # DD
            feats.append(token_down[idx + 1] - token_up[idx])    # UD
    return feats, None


class CollectorApp:
    def __init__(self, root):
        self.root = root
        self.events = []
        self.samples = []
        self.rep = 0

        root.title("Zbieranie probek keystroke - wlasciciel")
        root.geometry("560x320")

        self.info = tk.Label(
            root,
            text="Wpisz haslo:  {}\nzakoncz klawiszem ENTER.".format(PASSWORD),
            font=("Consolas", 14),
            justify="center",
        )
        self.info.pack(pady=12)

        self.entry = tk.Entry(root, font=("Consolas", 18), justify="center", show="\u2022")
        self.entry.pack(pady=8, ipady=6)
        self.entry.focus_set()

        self.progress = tk.Label(root, text="", font=("Consolas", 13))
        self.progress.pack(pady=8)

        self.status = tk.Label(root, text="", font=("Consolas", 11), fg="#444")
        self.status.pack(pady=4)

        self.hint = tk.Label(
            root,
            text="ESC = wyczysc biezaca probe   |   zamkniecie okna = zapisz zebrane",
            font=("Consolas", 9),
            fg="#888",
        )
        self.hint.pack(side="bottom", pady=8)

        root.bind("<KeyPress>", self.on_key_press)
        root.bind("<KeyRelease>", self.on_key_release)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.update_progress()

    def update_progress(self):
        self.progress.config(text="Zebrane proby: {} / {}".format(self.rep, TARGET_REPS))

    def reset_attempt(self):
        self.events = []
        self.entry.delete(0, tk.END)

    def on_key_press(self, event):
        if event.keysym == "Escape":
            self.reset_attempt()
            self.status.config(text="Proba wyczyszczona.", fg="#444")
            return
        self.events.append((event.keysym, "down", time.perf_counter()))

    def on_key_release(self, event):
        if event.keysym == "Escape":
            return
        self.events.append((event.keysym, "up", time.perf_counter()))
        if event.keysym == "Return":
            self.finalize_attempt()

    def finalize_attempt(self):
        feats, err = extract_features(self.events)
        if err is not None:
            self.status.config(text="Odrzucono: {}".format(err), fg="#b00020")
            self.reset_attempt()
            return

        self.rep += 1
        self.samples.append([SUBJECT_ID, 1, self.rep] + feats)
        self.status.config(text="Zapisano probe #{}".format(self.rep), fg="#0a7d28")
        self.reset_attempt()
        self.update_progress()

        if self.rep >= TARGET_REPS:
            self.save_and_exit()

    def save_and_exit(self):
        self.save()
        self.status.config(text="Zebrano komplet. Zapisano do pliku.", fg="#0a7d28")
        self.root.after(800, self.root.destroy)

    def on_close(self):
        self.save()
        self.root.destroy()

    def save(self):
        if not self.samples:
            return
        os.makedirs(_DATA_DIR, exist_ok=True)
        with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerows(self.samples)
        print("Zapisano {} probek -> {}".format(len(self.samples), OUTPUT_PATH))


def main():
    root = tk.Tk()
    CollectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
