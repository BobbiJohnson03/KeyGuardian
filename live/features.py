"""
Faza 2 / krok 1 - Ekstraktor cech free-text (dynamika pisania dowolnego tekstu).

W przeciwienstwie do projektu bazowego (stala fraza .tie5Roanl), tutaj cechy
musza byc niezalezne od tego, JAKI tekst zostal napisany. Liczymy wiec
statystyki agregowane w oknie ostatnich N klawiszy:

  - hold (czas przytrzymania klawisza)            : mean, std, median, p25, p75
  - DD  (keydown-keydown, latencja miedzy klawiszami): mean, std, median
  - UD  (keyup-keydown, "flight time")            : mean, std, median
  - predkosc pisania (klawisze / sekunde)
  - odsetek backspace
  - odsetek nakladajacych sie klawiszy (UD < 0)

Wektor ma stala dlugosc niezaleznie od dlugosci/tresci tekstu, dzieki czemu
moze trafic do sieci neuronowej.

PRYWATNOSC: modul operuje wylacznie na czasach i KATEGORII klawisza
(char / space / backspace / other). Nie przechowuje tresci ani hasel.

Zaleznosci: tylko numpy.
"""

import numpy as np

# Kolejnosc i nazwy cech (stala) - wykorzystywana tez przy zapisie do CSV.
FEATURE_NAMES = [
    "hold_mean", "hold_std", "hold_median", "hold_p25", "hold_p75",
    "dd_mean", "dd_std", "dd_median",
    "ud_mean", "ud_std", "ud_median",
    "typing_speed", "backspace_ratio", "overlap_ratio",
]
N_FEATURES = len(FEATURE_NAMES)

# Parametry okna i sanityzacji.
WINDOW_SIZE = 40        # liczba klawiszy w oknie
MAX_LATENCY = 2.0       # latencje powyzej (s) traktujemy jak pauze i przycinamy
MIN_KEYS_FOR_WINDOW = 20  # minimalna liczba klawiszy by policzyc sensowne cechy


def _safe_stats(values):
    """Zwraca (mean, std, median, p25, p75) odporne na pusta liste."""
    if len(values) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.std(arr)),
        float(np.median(arr)),
        float(np.percentile(arr, 25)),
        float(np.percentile(arr, 75)),
    )


def compute_window_features(events):
    """Liczy wektor cech dla okna zdarzen klawiszy.

    events: lista slownikow w kolejnosci pisania, kazdy z polami:
        {"category": str, "t_down": float, "t_up": float}
      category in {"char", "space", "backspace", "other"}

    Zwraca: np.ndarray dlugosci N_FEATURES albo None gdy za malo danych.
    """
    if len(events) < MIN_KEYS_FOR_WINDOW:
        return None

    holds = []
    dds = []
    uds = []
    n_backspace = 0
    n_overlap = 0

    for i, ev in enumerate(events):
        # hold time
        h = ev["t_up"] - ev["t_down"]
        if 0.0 <= h <= MAX_LATENCY:
            holds.append(h)

        if ev["category"] == "backspace":
            n_backspace += 1

        # latencje do nastepnego klawisza
        if i < len(events) - 1:
            nxt = events[i + 1]
            dd = nxt["t_down"] - ev["t_down"]
            ud = nxt["t_down"] - ev["t_up"]
            if 0.0 <= dd <= MAX_LATENCY:
                dds.append(dd)
            if ud < 0.0:
                n_overlap += 1
            if -MAX_LATENCY <= ud <= MAX_LATENCY:
                uds.append(ud)

    h_mean, h_std, h_med, h_p25, h_p75 = _safe_stats(holds)
    dd_mean, dd_std, dd_med, _, _ = _safe_stats(dds)
    ud_mean, ud_std, ud_med, _, _ = _safe_stats(uds)

    # predkosc pisania: klawisze / czas trwania okna
    total_time = events[-1]["t_down"] - events[0]["t_down"]
    typing_speed = (len(events) / total_time) if total_time > 0 else 0.0

    backspace_ratio = n_backspace / len(events)
    overlap_ratio = n_overlap / max(1, len(events) - 1)

    return np.array([
        h_mean, h_std, h_med, h_p25, h_p75,
        dd_mean, dd_std, dd_med,
        ud_mean, ud_std, ud_med,
        typing_speed, backspace_ratio, overlap_ratio,
    ], dtype=np.float64)


def sliding_windows(events, window_size=WINDOW_SIZE, step=None):
    """Generuje wektory cech dla kolejnych przesuwajacych sie okien.

    step domyslnie = window_size // 2 (okna nakladajace sie w 50%).
    Zwraca: np.ndarray (n_okien, N_FEATURES).
    """
    if step is None:
        step = max(1, window_size // 2)

    rows = []
    for start in range(0, len(events) - window_size + 1, step):
        window = events[start:start + window_size]
        feats = compute_window_features(window)
        if feats is not None:
            rows.append(feats)

    if not rows:
        return np.empty((0, N_FEATURES), dtype=np.float64)
    return np.vstack(rows)


def categorize_key(key_name):
    """Mapuje nazwe klawisza na kategorie (do celow prywatnosci i cech)."""
    if key_name in ("space",):
        return "space"
    if key_name in ("backspace", "delete"):
        return "backspace"
    # pojedyncze znaki drukowalne traktujemy jako 'char' (bez zapisu znaku!)
    if isinstance(key_name, str) and len(key_name) == 1:
        return "char"
    return "other"
