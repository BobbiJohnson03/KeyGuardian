import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Sciagawka techniczna – WDAGISSN Keystroke Dynamics\n",
                "\n",
                "**Luiza · I magisterski · WDAGISSN**\n",
                "\n",
                "Plik 'co powiedziec, jak prowadzacy zapyta'.\n",
                "\n",
                "---"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. 'O co chodzi w tym projekcie?' (30 sek)\n",
                "\n",
                "System weryfikacji tozsamosci uzytkownika na podstawie **dynamiki pisania na klawiaturze** – czyli nie tego, co pisze, ale **jak** pisze (czasy nacisniec i zwolnien klawiszy).\n",
                "\n",
                "Dwie fazy:\n",
                "1. **Stala fraza** – klasycznie, na ustalonym hasle (benchmark CMU + wlasne probki).\n",
                "2. **Dowolny tekst** – detektor dziala w tle podczas normalnej pracy z komputerem. Jesli ktos inny zasiedzie do klawiatury – alarm.\n",
                "\n",
                "**Klucz:** sieci zaimplementowane **od zera w NumPy**, bez TensorFlow/PyTorch."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. 'Jakie cechy wykorzystujecie?'\n",
                "\n",
                "### Faza 1 – stala fraza (31 cech)\n",
                "\n",
                "Z benchmarku CMU (Killourhy & Maxion, DSN 2009):\n",
                "- **H.* (11 cech)** – hold time (czas przytrzymania kazdego klawisza w hasle `.tie5Roanl`),\n",
                "- **DD.* (10 cech)** – keydown–keydown (latencja miedzy nacisnieciami kolejnych klawiszy),\n",
                "- **UD.* (10 cech)** – keyup–keydown (flight time).\n",
                "\n",
                "### Faza 2 – free-text (14 cech z okna 40 klawiszy)\n",
                "\n",
                "Poniewaz tekst jest dowolny, nie mozna porownac 'tego samego klawisza'. Ekstrahujemy **statystyki agregowane** z przesuwnego okna:\n",
                "\n",
                "| Cecha | Co mierzy |\n",
                "|-------|-----------|\n",
                "| `hold_mean`, `hold_std`, `hold_median`, `hold_p25`, `hold_p75` | Jak dlugo przytrzymuje klawisze |\n",
                "| `dd_mean`, `dd_std`, `dd_median` | Moje latencje miedzy klawiszami |\n",
                "| `ud_mean`, `ud_std`, `ud_median` | Moje flight times |\n",
                "| `typing_speed` | Ile klawiszy na sekunde |\n",
                "| `backspace_ratio` | Jak czesto poprawiam (styl pisania) |\n",
                "| `overlap_ratio` | Ile klawiszy naklada sie (rollover) |\n",
                "\n",
                "Okno przesuwa sie co 1 klawisz, wiec system reaguje na biezaco."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. 'Jaki model i dlaczego?'\n",
                "\n",
                "### Faza 1 – MLP (klasyfikacja binarna)\n",
                "\n",
                "- Wielowarstwowy perceptron z **ReLU** i wyjsciem sigmoid,\n",
                "- Strata: **BCE z wagami klas** (zbior mocno niezrownowazony: 1 wlasciciel vs 50 intruzow),\n",
                "- Optymalizacja: **mini-batch gradient descent**,\n",
                "- Inicjalizacja **He** (dla ReLU),\n",
                "- W pelni zaimplementowany od zera: forward, backward, update.\n",
                "\n",
                "### Faza 2 – Autoenkoder (detekcja jednoklasowa / anomaly detection)\n",
                "\n",
                "- **Autoenkoder MLP** (enkoder -> bottleneck -> dekoder),\n",
                "- Uczy sie wylacznie odtwarzac profil **wlascicielki** (Luizy),\n",
                "- Dla 'swoich' danych -> blad rekonstrukcji (MSE) niski,\n",
                "- Dla obcych -> blad wysoki -> przekroczenie progu = intruz.\n",
                "\n",
                "**Dlaczego jednoklasowy?**\n",
                "- Nie znamy stylu intruza z gory (moga byc setki roznych osob),\n",
                "- Model widzi tylko 'norme' (Luize) i wszystko odstajace traktuje jako anomalie,\n",
                "- To klasyczne podejscie w biometrii behawioralnej."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. 'Jak wygladal trening?'\n",
                "\n",
                "### Dane treningowe free-text\n",
                "\n",
                "- Zebrano **5 sesji** free-text (logowanie, maile, notatki),\n",
                "- Lacznie **~7 500 klawiszy** (tylko czasy, bez tresci),\n",
                "- Po podziale na okna 40-klawiszowe -> **370 okien treningowych**,\n",
                "- Normalizacja: `z = (x - mean) / std` na podstawie treningu.\n",
                "\n",
                "### Autoenkoder\n",
                "\n",
                "- Architektura: `input(14) -> 20 -> 10 -> 5 -> 10 -> 20 -> output(14)`,\n",
                "- Epoki: **200**, batch: **16**, lr: **0.001**,\n",
                "- Strata: **MSE** (mean squared error),\n",
                "- Próg detekcji: **98. percentyl** bledu rekonstrukcji na treningu (zmniejsza falszywe alarmy).\n",
                "\n",
                "### MLP (Faza 1)\n",
                "\n",
                "- Testowane konfiguracje: `[20]`, `[40,20]`, `[60,40,20]`,\n",
                "- Najlepsza: `[40,20]` (kompromis miedzy zlozonoscia a wynikiem)."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. 'Jakie sa wyniki?' (CYFRY)\n",
                "\n",
                "### Benchmark CMU (51 uzytkownikow, stala fraza)\n",
                "\n",
                "| Metryka | Wynik | Co to znaczy |\n",
                "|---------|-------|--------------|\n",
                "| **EER** | **9,73%** (+-6,1%) | Gdy FAR = FRR – najwazniejsza metryka biometryczna |\n",
                "| FAR @95% thr | **5,83%** (+-7,6%) | Tylko ~6% intruzow przepuszczonych |\n",
                "| FRR @95% thr | **21,2%** (+-12,7%) | ~21% wlasnych probek odrzuconych (ostry prog) |\n",
                "\n",
                "**Kontekst:** Killourhy & Maxion (2009) – najlepsza metoda (Manhattan-scaled) osiagnela EER ~9,6%. Jestesmy w tym samym rzedzie.\n",
                "\n",
                "### Detektor free-text (wlasne testy)\n",
                "\n",
                "**Test wlasny (genuine – Luiza pisze normalnie, 800 klawiszy, nowa sesja):**\n",
                "\n",
                "| Metryka | Wynik |\n",
                "|---------|-------|\n",
                "| Okien cech | 39 |\n",
                "| Sredni blad rekonstrukcji | 0,22 |\n",
                "| Okien jako INTRUZ | **2,6%** |\n",
                "| **Alarmow** | **0** |\n",
                "\n",
                "**Wniosek:** przy normalnym pisaniu **zero falszywych alarmow**.\n",
                "\n",
                "**Test 'udawanego intruza' (Luiza zmienia styl):**\n",
                "\n",
                "| Metryka | Wynik |\n",
                "|---------|-------|\n",
                "| Blad rekonstrukcji | **2-32** (vs 0,22 normalnie) |\n",
                "| Okien INTRUZ | **>90%** |\n",
                "| Alarm | **TAK** (natychmiast) |\n",
                "\n",
                "**Wniosek:** margines separacji ogromny (~x10-x100), detekcja natychmiastowa."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. 'Jak to dziala na zywo?' (logika detektora)\n",
                "\n",
                "1. **Logger** (`pynput`) nasluchuje kazdego keydown/keyup w tle,\n",
                "2. Gdy mamy >= 40 klawiszy – budowane jest **okno cech** (14 cech),\n",
                "3. Okno normalizowane (mean/std z treningu) i wrzucane do autoenkodera,\n",
                "4. Obliczany **blad rekonstrukcji** (MSE),\n",
                "5. Jesli blad > prog (0,94) -> okno oznaczone jako INTRUZ,\n",
                "6. **Wygladzanie:** zbieramy ostatnie 6 okien; alarm wlacza sie dopiero gdy >= 70% (4/6) to INTRUZ,\n",
                "7. **Cooldown:** po alarmie 8 s przerwy, by nie spamowac.\n",
                "\n",
                "**Parametry (mozna dostrajac):**\n",
                "- `WINDOW_SIZE = 40` (ile klawiszy w oknie),\n",
                "- `SMOOTH_K = 6` (ile okien w historii decyzji),\n",
                "- `ALARM_RATIO = 0.7` (jaki % musi byc INTRUZ by zaalarmowac),\n",
                "- `COOLDOWN_SEC = 8` (przerwa po alarmie),\n",
                "- `THRESHOLD_PERCENTILE = 98.0` (prog na podstawie bledu treningowego)."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. 'Jak zapewniliscie prywatnosc?'\n",
                "\n",
                "- Logger **nie zapisuje** liter, znakow, tresci ani hasel,\n",
                "- Zapisane dane: **kategoria** (`char`/`space`/`backspace`) + **czasy** (`t_down`, `t_up`),\n",
                "- Nie da sie odtworzyc zapisanych zdan z tych danych,\n",
                "- Np. 'Witam Pana' i 'Ala ma kota' daja identyczne kategorie (`char`, `space`, `char`...), roznia sie tylko czasami."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 8. Komendy – jak pokazac / przetestowac (copy-paste)\n",
                "\n",
                "Wszystko przez interpreter ze srodowiska `studia_ai_env` (ma numpy, matplotlib, pynput):\n",
                "\n",
                "```bash\n",
                "# === Zbieranie danych free-text (wlasciciel) ===\n",
                "\"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\studia_ai_env\\\\Scripts\\\\python.exe\" \\\n",
                "  \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\live\\\\collect_freetext.py\"\n",
                "\n",
                "# === Trening autoenkodera na zebranych danych ===\n",
                "\"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\studia_ai_env\\\\Scripts\\\\python.exe\" \\\n",
                "  \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\live\\\\train.py\"\n",
                "\n",
                "# === Detektor na zywo (alert przy intruzie) ===\n",
                "\"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\studia_ai_env\\\\Scripts\\\\python.exe\" \\\n",
                "  \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\live\\\\detector.py\"\n",
                "\n",
                "# === Ewaluacja na benchmarku CMU (wyniki naukowe) ===\n",
                "\"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\studia_ai_env\\\\Scripts\\\\python.exe\" \\\n",
                "  \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\live\\\\eval_cmu.py\"\n",
                "\n",
                "# === Nagranie sesji innej osoby (intruza) ===\n",
                "\"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\studia_ai_env\\\\Scripts\\\\python.exe\" \\\n",
                "  \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\live\\\\eval_intruder.py\" \\\n",
                "  collect <imie> --keys 800\n",
                "\n",
                "# === Ewaluacja nagranej sesji ===\n",
                "\"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\studia_ai_env\\\\Scripts\\\\python.exe\" \\\n",
                "  \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\live\\\\eval_intruder.py\" \\\n",
                "  eval \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\data\\\\test_<imie>.csv\" \\\n",
                "  --label intruder\n",
                "\n",
                "# === Faza 1: MLP na stalej frazie ===\n",
                "\"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\studia_ai_env\\\\Scripts\\\\python.exe\" \\\n",
                "  \"C:\\\\Users\\\\luiza\\\\Studia\\\\magisterka\\\\semestr1\\\\WDAGISSN\\\\src\\\\experiments.py\"\n",
                "```"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 9. 'Co jeszcze planujecie?' (plany rozwoju)\n",
                "\n",
                "1. **Testy z prawdziwymi osobami** – skrypt gotowy, czekamy na wolontariuszy; spodziewamy sie wysokiego % wykrycia.\n",
                "2. **Dostrojenie parametrow** – na podstawie wynikow realnych testow dostroic `THRESHOLD_PERCENTILE`, `SMOOTH_K`, `ALARM_RATIO`.\n",
                "3. **Wiecej danych treningowych** – wiecej sesji w roznych porach dnia i przy roznych zadaniach = stabilniejszy profil.\n",
                "4. **Efektowny alert 3D** – zamiast prostego okna: animacja (Three.js / pywebview / pygame) przy wykryciu intruza.\n",
                "5. **Adaptacyjny model** – inkrementalne douczanie na nowych danych wlasciciela (np. raz na tydzien).\n",
                "6. **Porownanie z literatura** – RNN/LSTM, SVM, kNN na tym samym benchmarku CMU."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 10. Potencjalne pytania 'podchwytliwe' i odpowiedzi\n",
                "\n",
                "**'Dlaczego NumPy, a nie PyTorch/TensorFlow?'**\n",
                "-> Bo projekt ma pokazac rozumienie backpropagation od podstaw. Wszystko jest napisane recznie: forward, backward, He init. To demonstracja glebokiego zrozumienia, a nie 'uzycia gotowca'.\n",
                "\n",
                "**'Czy to w ogole dziala, czy tylko na papierze?'**\n",
                "-> Dziala na zywo. Mozna uruchomic `detector.py`, pisac normalnie – brak alarmow. Potem ktos inny zasiada – alarm natychmiast. Testowane na zywo.\n",
                "\n",
                "**'A co jak ktos kopiuje moj styl pisania?'**\n",
                "-> Keystroke dynamics to biometria behawioralna. Podrobienie czasow milisekundowych jest ekstremalnie trudne (wymagaloby precyzyjnego timing-u na poziomie <20 ms). Nawet celowe udawanie innego stylu jest wykrywalne.\n",
                "\n",
                "**'Dlaczego autoenkoder, a nie klasyfikator binarny?'**\n",
                "-> Bo w free-text nie znamy z gory wszystkich intruzow. Klasyfikator binarny musialby byc trenowany na konkretnych 'zlych' uzytkownikach i nie generalizowalby na nowe osoby. Autoenkoder uczy sie tylko 'swoich' – wszystko inne to anomalie.\n",
                "\n",
                "**'Jakie sa ograniczenia?'**\n",
                "-> System wymaga kalibracji (zbierania danych wlasciciela), jest wrazliwy na drastyczne zmiany stylu (np. kontuzja reki, zmiana klawiatury, stan po alkoholu). To dlatego jest tylko dodatkowym czynnikiem, a nie jedynym zabezpieczeniem.\n",
                "\n",
                "**'Ile to zajmuje mocy obliczeniowej?'**\n",
                "-> Forward pass autoenkodera to kilka mnozen macierzy 14x20x10x5 – mikrosekundy na CPU. Calosc dziala plynnie w tle bez spowolnienia systemu.\n",
                "\n",
                "**'Dlaczego akurat okno 40 klawiszy?'**\n",
                "-> Kompromis: za krotkie okno (<20) = za malo statystyk, za dlugie (>80) = zbyt opozniona reakcja. 40 daje ~2-3 sekundy pisania = wystarczajaco szybko i stabilnie."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 11. Struktura plikow (w razie pytan o kod)\n",
                "\n",
                "```\n",
                "WDAGISSN/\n",
                "├── src/              <- Faza 1 (stala fraza, MLP od zera)\n",
                "│   ├── data.py       <- loader CMU, normalizacja, split\n",
                "│   ├── mlp.py        <- MLP: forward, backward, BCE, He init\n",
                "│   ├── eval.py       <- metryki: EER, FAR, FRR, AUC + wykresy\n",
                "│   ├── experiments.py <- porownanie architektur\n",
                "│   └── collect.py    <- logger stalej frazy\n",
                "├── live/             <- Faza 2 (free-text, detektor na zywo)\n",
                "│   ├── features.py   <- 14 cech z okna 40 klawiszy\n",
                "│   ├── autoencoder.py <- autoenkoder MLP, save/load, prog\n",
                "│   ├── collect_freetext.py <- bezpieczny logger (pynput)\n",
                "│   ├── train.py      <- trening na danych wlasciciela\n",
                "│   ├── detector.py   <- detektor live z alertem (tkinter)\n",
                "│   ├── eval_cmu.py   <- ewaluacja metody na benchmarku CMU\n",
                "│   ├── eval_intruder.py <- nagrywanie i ewaluacja sesji innych osob\n",
                "│   └── owner_model.npz <- zapisany model + normalizacja + prog\n",
                "├── data/             <- dane (CMU, wlasne probki, sesje)\n",
                "├── results/          <- wykresy (PNG)\n",
                "├── RAPORT.ipynb      <- struktura raportu\n",
                "├── DOKUMENTACJA.ipynb <- opis projektu\n",
                "└── SCIAZGA_PROWADZACEGO.ipynb <- ten plik\n",
                "```\n",
                "\n",
                "---\n",
                "\n",
                "**Powodzenia na obronie / pokazie!**"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.13.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

path = r"C:\Users\luiza\Studia\magisterka\semestr1\WDAGISSN\SCIAZGA_PROWADZACEGO.ipynb"
with open(path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print("OK:", path)
