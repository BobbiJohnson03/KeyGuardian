"""
Faza 2 / krok 2 - Autoenkoder MLP zaimplementowany od zera (numpy).

Idea detekcji jednoklasowej (novelty detection):
  - autoenkoder uczy sie ODTWARZAC (kompresowac i rekonstruowac) WYLACZNIE
    profil pisania wlasciciela,
  - dla danych podobnych do wlasciciela blad rekonstrukcji (MSE) jest maly,
  - gdy pisze ktos inny, wektor cech odbiega od wyuczonego rozkladu ->
    blad rekonstrukcji rosnie -> przekroczenie progu = INTRUZ.

Architektura: symetryczna, enkoder -> waska warstwa (bottleneck) -> dekoder.
Aktywacja ReLU w warstwach ukrytych, LINIOWE wyjscie, strata MSE.
Inicjalizacja He, mini-batch gradient descent.

Zaleznosci: tylko numpy (bez frameworkow ML).
"""

import numpy as np


def _relu(z):
    return np.maximum(0.0, z)


def _relu_grad(z):
    return (z > 0.0).astype(z.dtype)


class Autoencoder:
    def __init__(self, input_dim, encoder_layers=(10, 4), lr=0.01, seed=42):
        """
        input_dim      - liczba cech wejsciowych
        encoder_layers - rozmiary warstw enkodera, ostatnia = bottleneck
                         (dekoder jest lustrzanym odbiciem)
        lr             - wspolczynnik uczenia
        """
        self.input_dim = input_dim
        self.encoder_layers = list(encoder_layers)
        self.lr = lr
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Pelna lista rozmiarow: wejscie -> enkoder -> dekoder (lustro) -> wyjscie
        enc = [input_dim] + self.encoder_layers
        dec = self.encoder_layers[::-1][1:] + [input_dim]
        self.layer_sizes = enc + dec

        self.weights = []
        self.biases = []
        self._init_parameters()

    def _init_parameters(self):
        self.weights, self.biases = [], []
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            std = np.sqrt(2.0 / fan_in)  # He
            self.weights.append(self.rng.normal(0.0, std, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    # ------------------------------------------------------------------
    def _forward(self, X):
        activations = [X]
        pre_acts = []
        a = X
        n = len(self.weights)
        for i in range(n):
            z = a @ self.weights[i] + self.biases[i]
            pre_acts.append(z)
            # wszystkie warstwy ReLU oprocz wyjsciowej (liniowa)
            a = z if i == n - 1 else _relu(z)
            activations.append(a)
        return a, {"activations": activations, "pre_acts": pre_acts}

    @staticmethod
    def _mse(X, X_hat):
        return float(np.mean(np.sum((X_hat - X) ** 2, axis=1)))

    def _backward(self, cache, X):
        activations = cache["activations"]
        pre_acts = cache["pre_acts"]
        n = len(self.weights)
        m = X.shape[0]

        grads_W = [None] * n
        grads_b = [None] * n

        X_hat = activations[-1]
        # dL/dz dla wyjscia liniowego + MSE (suma po cechach, srednia po probkach)
        delta = (2.0 / m) * (X_hat - X)

        for i in reversed(range(n)):
            a_prev = activations[i]
            grads_W[i] = a_prev.T @ delta
            grads_b[i] = np.sum(delta, axis=0, keepdims=True)
            if i > 0:
                dz = delta @ self.weights[i].T
                delta = dz * _relu_grad(pre_acts[i - 1])

        return grads_W, grads_b

    def _update(self, grads_W, grads_b):
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * grads_W[i]
            self.biases[i] -= self.lr * grads_b[i]

    # ------------------------------------------------------------------
    def fit(self, X, epochs=300, batch_size=32, X_val=None, verbose=False):
        n = X.shape[0]
        history = {"loss": [], "val_loss": []}
        for epoch in range(epochs):
            perm = self.rng.permutation(n)
            X_sh = X[perm]
            for start in range(0, n, batch_size):
                xb = X_sh[start:start + batch_size]
                _, cache = self._forward(xb)
                gW, gb = self._backward(cache, xb)
                self._update(gW, gb)

            x_hat, _ = self._forward(X)
            history["loss"].append(self._mse(X, x_hat))
            if X_val is not None:
                xv_hat, _ = self._forward(X_val)
                history["val_loss"].append(self._mse(X_val, xv_hat))

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                msg = "epoch {:4d}  loss={:.5f}".format(epoch, history["loss"][-1])
                if history["val_loss"]:
                    msg += "  val_loss={:.5f}".format(history["val_loss"][-1])
                print(msg)
        return history

    # ------------------------------------------------------------------
    def reconstruction_error(self, X):
        """Blad rekonstrukcji (MSE) dla kazdej probki osobno -> wektor (n,)."""
        x_hat, _ = self._forward(X)
        return np.mean((x_hat - X) ** 2, axis=1)

    def predict_intruder(self, X, threshold):
        """1 = intruz (blad > prog), 0 = wlasciciel."""
        return (self.reconstruction_error(X) > threshold).astype(int)


    # ------------------------------------------------------------------
    def save(self, path, extra=None):
        """Zapisuje architekture + wagi (+ opcjonalne dane, np. mean/std/prog)."""
        data = {
            "input_dim": np.array(self.input_dim),
            "encoder_layers": np.array(self.encoder_layers),
            "lr": np.array(self.lr),
            "n_layers": np.array(len(self.weights)),
        }
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            data["W{}".format(i)] = W
            data["b{}".format(i)] = b
        if extra:
            for k, v in extra.items():
                data["extra_" + k] = np.asarray(v)
        np.savez(path, **data)

    @classmethod
    def load(cls, path):
        """Wczytuje model. Zwraca (model, extra_dict)."""
        d = np.load(path, allow_pickle=False)
        model = cls(
            input_dim=int(d["input_dim"]),
            encoder_layers=tuple(int(x) for x in d["encoder_layers"]),
            lr=float(d["lr"]),
        )
        n = int(d["n_layers"])
        model.weights = [d["W{}".format(i)] for i in range(n)]
        model.biases = [d["b{}".format(i)] for i in range(n)]
        extra = {k[len("extra_"):]: d[k] for k in d.files if k.startswith("extra_")}
        return model, extra


def select_threshold(errors, percentile=95.0):
    """Dobiera prog jako percentyl bledow rekonstrukcji wlasciciela.

    percentile=95 oznacza, ze ok. 5% wlasnych okien wlasciciela moze przekroczyc
    prog (kontrola fałszywych alarmow / FRR). Zwraca wartosc progu.
    """
    return float(np.percentile(errors, percentile))
