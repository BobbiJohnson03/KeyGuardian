# Dane — CMU Keystroke Dynamics Benchmark

## Skąd pobrać
Strona: https://www.cs.cmu.edu/~keystroke/

Pobierz plik w formacie CSV (bez rejestracji). Najczęściej nazywa się:

```
DSL-StrongPasswordData.csv
```

## Gdzie umieścić
Wrzuć pobrany plik **bezpośrednio do tego folderu** (`WDAGISSN/data/`), tak aby ścieżka wyglądała:

```
WDAGISSN/data/DSL-StrongPasswordData.csv
```

## Opis datasetu
- 51 użytkowników, każdy wpisywał hasło `.tie5Roanl` 400 razy (8 sesji × 50 powtórzeń).
- Kolumny:
  - `subject` — identyfikator użytkownika (np. `s002`)
  - `sessionIndex` — numer sesji (1–8)
  - `rep` — numer powtórzenia (1–50)
  - `H.*` — czas przytrzymania klawisza (hold / dwell time)
  - `DD.*` — czas keydown–keydown
  - `UD.*` — czas keyup–keydown
- Razem 31 kolumn cech czasowych.

## Cytowanie (do raportu)
K. S. Killourhy and R. A. Maxion, "Comparing Anomaly-Detection Algorithms
for Keystroke Dynamics," DSN 2009.
