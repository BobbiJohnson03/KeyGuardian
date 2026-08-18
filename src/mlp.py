"""
Krok 2 - Wielowarstwowa siec neuronowa (MLP) napisana od zera.

Implementacja wykorzystuje wylacznie numpy (bez frameworkow ML):
  - dowolna liczba warstw ukrytych (parametr hidden_layers, np. [16] lub [32, 16]),
  - aktywacja ReLU w warstwach ukrytych, Sigmoid na wyjsciu,
  - wazona binarna entropia krzyzowa (Binary Cross-Entropy) jako funkcja straty,
  - propagacja wsteczna liczona recznie, mini-batch gradient descent,
  - inicjalizacja He (stabilna dla ReLU),
  - historia treningu (loss/accuracy) do wykresow zbieznosci.

Szybki test:
    python src/mlp.py
"""

import numpy as np


def _relu(z):
    return np.maximum(0.0, z)


def _relu_grad(z):
    return (z > 0.0).astype(z.dtype)


def _sigmoid(z):
    # stabilna numerycznie wersja sigmoidy
    out = np.empty_like(z)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[neg])
    out[neg] = exp_z / (1.0 + exp_z)
    return out


class MLP:
    def __init__(self, input_dim, hidden_layers=(16,), lr=0.01, seed=42):
        """
        input_dim     - liczba cech wejsciowych (31 dla keystroke)
        hidden_layers - krotka/lista rozmiarow warstw ukrytych
        lr            - wspolczynnik uczenia
        seed          - ziarno losowe (reprodukowalnosc)
        """
        self.input_dim = input_dim
        self.hidden_layers = list(hidden_layers)
        self.lr = lr
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Rozmiary kolejnych warstw: wejscie -> ukryte -> wyjscie (1 neuron).
        self.layer_sizes = [input_dim] + self.hidden_layers + [1]
        self.weights = []
        self.biases = []
        self._init_parameters()

    def _init_parameters(self):
        """Inicjalizacja He dla wag, zera dla biasow."""
        self.weights, self.biases = [], []
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            std = np.sqrt(2.0 / fan_in)  # He
            W = self.rng.normal(0.0, std, size=(fan_in, fan_out))
            b = np.zeros((1, fan_out))
            self.weights.append(W)
            self.biases.append(b)

    # ------------------------------------------------------------------
    # Propagacja w przod
    # ------------------------------------------------------------------
    def _forward(self, X):
        """Zwraca (aktywacja_wyjsciowa, cache).

        cache przechowuje listy z_l oraz a_l potrzebne do backpropagacji.
        """
        activations = [X]
        pre_acts = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            pre_acts.append(z)
            if i < n_layers - 1:
                a = _relu(z)            # warstwy ukryte
            else:
                a = _sigmoid(z)         # warstwa wyjsciowa
            activations.append(a)
        return a, {"activations": activations, "pre_acts": pre_acts}

    # ------------------------------------------------------------------
    # Funkcja straty
    # ------------------------------------------------------------------
    @staticmethod
    def _bce(y_true, y_pred, sample_weights=None):
        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        per_sample = -(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
        if sample_weights is not None:
            per_sample = per_sample * sample_weights
            return float(np.sum(per_sample) / np.sum(sample_weights))
        return float(np.mean(per_sample))

    def _sample_weights(self, y, class_weights):
        if class_weights is None:
            return np.ones_like(y)
        w = np.where(y == 1, class_weights["pos"], class_weights["neg"])
        return w

    # ------------------------------------------------------------------
    # Propagacja wsteczna (jeden mini-batch)
    # ------------------------------------------------------------------
    def _backward(self, cache, y, sample_weights):
        activations = cache["activations"]
        pre_acts = cache["pre_acts"]
        n_layers = len(self.weights)
        m = y.shape[0]

        grads_W = [None] * n_layers
        grads_b = [None] * n_layers

        y_pred = activations[-1]
        # Wazona pochodna BCE+sigmoid: delta = w * (p - y) / sum(w)
        norm = np.sum(sample_weights)
        delta = sample_weights * (y_pred - y) / norm

        for i in reversed(range(n_layers)):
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
    # Trening
    # ------------------------------------------------------------------
    def fit(self, X, y, epochs=200, batch_size=32, class_weights=None,
            X_val=None, y_val=None, verbose=False):
        """Trenuje siec. Zwraca historie (loss/accuracy na epoke)."""
        y = y.reshape(-1, 1)
        n = X.shape[0]
        history = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}

        for epoch in range(epochs):
            # losowe przetasowanie probek w kazdej epoce
            perm = self.rng.permutation(n)
            X_sh, y_sh = X[perm], y[perm]

            for start in range(0, n, batch_size):
                xb = X_sh[start:start + batch_size]
                yb = y_sh[start:start + batch_size]
                sw = self._sample_weights(yb, class_weights)
                _, cache = self._forward(xb)
                gW, gb = self._backward(cache, yb, sw)
                self._update(gW, gb)

            # metryki po epoce (na pelnym zbiorze treningowym)
            p_tr, _ = self._forward(X)
            sw_tr = self._sample_weights(y, class_weights)
            history["loss"].append(self._bce(y, p_tr, sw_tr))
            history["acc"].append(self._accuracy(y, p_tr))

            if X_val is not None and y_val is not None:
                yv = y_val.reshape(-1, 1)
                p_val, _ = self._forward(X_val)
                sw_val = self._sample_weights(yv, class_weights)
                history["val_loss"].append(self._bce(yv, p_val, sw_val))
                history["val_acc"].append(self._accuracy(yv, p_val))

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                msg = "epoch {:4d}  loss={:.4f}  acc={:.4f}".format(
                    epoch, history["loss"][-1], history["acc"][-1])
                if history["val_loss"]:
                    msg += "  val_loss={:.4f}  val_acc={:.4f}".format(
                        history["val_loss"][-1], history["val_acc"][-1])
                print(msg)

        return history

    # ------------------------------------------------------------------
    # Predykcja
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        p, _ = self._forward(X)
        return p

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    @staticmethod
    def _accuracy(y_true, y_pred, threshold=0.5):
        preds = (y_pred >= threshold).astype(int)
        return float(np.mean(preds == y_true.astype(int)))


def _self_test():
    """Szybki test: czy siec uczy sie na prawdziwych danych (spadek loss)."""
    from data import prepare_data

    data = prepare_data()
    net = MLP(input_dim=data["X_train"].shape[1], hidden_layers=[16], lr=0.01)
    hist = net.fit(
        data["X_train"], data["y_train"],
        epochs=200, batch_size=32,
        class_weights=data["class_weights"],
        X_val=data["X_test"], y_val=data["y_test"],
        verbose=True,
    )
    print("-")
    print("Loss start -> koniec: {:.4f} -> {:.4f}".format(hist["loss"][0], hist["loss"][-1]))
    print("Acc  train / test:    {:.4f} / {:.4f}".format(hist["acc"][-1], hist["val_acc"][-1]))


if __name__ == "__main__":
    _self_test()
