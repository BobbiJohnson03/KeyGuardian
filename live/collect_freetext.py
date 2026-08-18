"""
Faza 2 / krok 3 - Logger free-text (zbieranie profilu pisania wlasciciela).

Globalny nasluch klawiatury (pynput) dziala w tle, gdy normalnie korzystasz z
komputera (przegladarka, edytor, cokolwiek). Rejestruje rytm pisania, aby model
nauczyl sie Twojego stylu.

>>> PRYWATNOSC <<<
Zapisywane sa WYLACZNIE:
  - kategoria klawisza: char / space / backspace  (NIE konkretny znak),
  - czas nacisniecia (t_down) i zwolnienia (t_up).
NIE jest zapisywana tresc, hasla ani to, jakich liter uzywasz. Klawisze
modyfikujace i funkcyjne (Shift, Ctrl, strzalki...) sa ignorowane.

Dane dopisywane sa do data/owner_freetext.csv (kolejne sesje = lepszy profil).

Uruchomienie (interpreter ze studia_ai_env):
    "C:\\...\\studia_ai_env\\Scripts\\python.exe" live/collect_freetext.py

Zatrzymanie: automatycznie po zebraniu TARGET_KEYS klawiszy albo Ctrl+C w terminalu.
"""

import csv
import os
import threading
import time

from pynput import keyboard

# ---------------------------------------------------------------------------
# Konfiguracja
# ---------------------------------------------------------------------------
TARGET_KEYS = 1500   # ile klawiszy zebrac w jednej sesji (auto-stop)
PROGRESS_EVERY = 100

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "data"))
OUTPUT_PATH = os.path.join(_DATA_DIR, "owner_freetext.csv")
CSV_HEADER = ["session", "category", "t_down", "t_up"]

# Stan zbierania
_events = []          # lista zdarzen {category, t_down, t_up}
_pending = {}         # klawisz -> indeks zdarzenia oczekujacego na t_up
_lock = threading.Lock()
_listener = None


def _category(key):
    """Mapuje klawisz pynput na kategorie (bez ujawniania znaku)."""
    if key == keyboard.Key.space:
        return "space"
    if key in (keyboard.Key.backspace, keyboard.Key.delete):
        return "backspace"
    if isinstance(key, keyboard.KeyCode) and key.char is not None:
        return "char"
    return "other"


def _completed_count():
    return sum(1 for e in _events if e["t_up"] is not None)


def on_press(key):
    cat = _category(key)
    if cat == "other":
        return  # ignorujemy modyfikatory / klawisze funkcyjne
    if key in _pending:
        return  # klawisz juz wcisniety (autorepeat) - pomijamy
    t = time.perf_counter()
    with _lock:
        _events.append({"category": cat, "t_down": t, "t_up": None})
        _pending[key] = len(_events) - 1


def on_release(key):
    if key not in _pending:
        return
    t = time.perf_counter()
    with _lock:
        idx = _pending.pop(key)
        _events[idx]["t_up"] = t

    done = _completed_count()
    if done % PROGRESS_EVERY == 0:
        print("  zebrano klawiszy: {} / {}".format(done, TARGET_KEYS))
    if done >= TARGET_KEYS:
        print("Osiagnieto cel sesji.")
        return False  # zatrzymuje listener


def save():
    """Dopisuje zebrane (kompletne) zdarzenia do pliku CSV."""
    completed = [e for e in _events if e["t_up"] is not None]
    if not completed:
        print("Brak danych do zapisu.")
        return

    os.makedirs(_DATA_DIR, exist_ok=True)
    session_id = int(time.time())
    write_header = not os.path.exists(OUTPUT_PATH)
    with open(OUTPUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_HEADER)
        for e in completed:
            writer.writerow([session_id, e["category"],
                             "{:.6f}".format(e["t_down"]),
                             "{:.6f}".format(e["t_up"])])
    print("Zapisano {} zdarzen (sesja {}) -> {}".format(
        len(completed), session_id, OUTPUT_PATH))


def main():
    print("=== Zbieranie profilu pisania (free-text) ===")
    print("Pisz normalnie, korzystaj z komputera jak zwykle.")
    print("Zapisywane sa tylko czasy i kategorie klawiszy - NIE tresc.")
    print("Cel: {} klawiszy. Stop: automatyczny lub Ctrl+C.\n".format(TARGET_KEYS))

    global _listener
    _listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    _listener.start()
    try:
        _listener.join()
    except KeyboardInterrupt:
        print("\nPrzerwano recznie.")
        _listener.stop()
    finally:
        save()


if __name__ == "__main__":
    main()
