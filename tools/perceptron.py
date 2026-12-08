"""
Perceptron à une seule entrée (sigmoïde + erreur quadratique).

Modèle :   z = w*x + b      ŷ = σ(z)      L = ½(ŷ - t)²

Cycle d'apprentissage :
    1. propagation avant
    2. calcul de l'erreur
    3. rétropropagation (règle de la chaîne)
    4. mise à jour des paramètres
"""

import json
import math
import os
import random


def sigmoid(z: float) -> float:
    """σ(z) = 1 / (1 + e^-z)"""
    return 1.0 / (1.0 + math.exp(-z))


def loss(y_hat: float, target: float) -> float:
    """L = ½(ŷ - t)²"""
    return 0.5 * (y_hat - target) ** 2


class Perceptron:
    def __init__(self, w: float = None, b: float = 0.0, lr: float = 0.1, seed: int = None,
                 x_mean: float = 0.0, x_std: float = 1.0):
        """
        w      : poids initial (aléatoire si None)
        b      : biais initial
        lr     : taux d'apprentissage η (hyperparamètre)
        seed   : graine pour rendre l'initialisation aléatoire reproductible
        x_mean : moyenne des entrées (normalisation, voir from_data)
        x_std  : écart-type des entrées (normalisation, voir from_data)
        """
        if seed is not None:
            random.seed(seed)
        self.w = w if w is not None else random.uniform(-1, 1)
        self.b = b
        self.lr = lr
        self.x_mean = x_mean
        self.x_std = x_std if x_std > 0 else 1.0  # évite la division par zéro

    @classmethod
    def from_data(cls, data: list[tuple[float, float]], **kwargs) -> "Perceptron":
        """
        Crée un Perceptron en calculant automatiquement la normalisation
        (moyenne / écart-type) à partir des x du jeu de données.

        Indispensable quand les x sont grands (ex: températures 20-120) :
        sans normalisation, z = w*x + b sature la sigmoïde et le gradient
        devient nul -> le modèle n'apprend plus rien.
        """
        xs = [x for x, _ in data]
        mean = sum(xs) / len(xs)
        var = sum((x - mean) ** 2 for x in xs) / len(xs)
        std = math.sqrt(var)
        return cls(x_mean=mean, x_std=std, **kwargs)

    def _normalize(self, x: float) -> float:
        """Normalise l'entrée : x_norm = (x - mean) / std."""
        return (x - self.x_mean) / self.x_std

    def forward(self, x: float) -> tuple[float, float]:
        """Retourne (z, ŷ). L'entrée x (brute) est normalisée en interne."""
        x_norm = self._normalize(x)
        z = self.w * x_norm + self.b
        y_hat = sigmoid(z)
        return z, y_hat

    def predict(self, x: float) -> float:
        return self.forward(x)[1]

    def backward(self, x: float, y_hat: float, target: float) -> dict:
        """Calcule les gradients grâce à la règle de la chaîne."""
        dL_dyhat = y_hat - target          # dérivée de ½(ŷ - t)²
        dyhat_dz = y_hat * (1.0 - y_hat)   # σ'(z) = ŷ(1 - ŷ)
        delta = dL_dyhat * dyhat_dz        # δ = dL/dz
        x_norm = self._normalize(x)
        return {
            "dL_dyhat": dL_dyhat,
            "dyhat_dz": dyhat_dz,
            "delta": delta,
            "dL_dw": delta * x_norm,       # dz/dw = x_norm
            "dL_db": delta,                # dz/db = 1
        }

    def update(self, grads: dict) -> None:
        """Descente de gradient."""
        self.w -= self.lr * grads["dL_dw"]
        self.b -= self.lr * grads["dL_db"]

    def train_step(self, x: float, target: float, verbose: bool = False) -> float:
        """Avant -> erreur -> arrière -> mise à jour. Retourne l'erreur avant la mise à jour."""
        z, y_hat = self.forward(x)
        error = loss(y_hat, target)
        grads = self.backward(x, y_hat, target)

        if verbose:
            print("--- Propagation avant ---")
            print(f"z = {z:.4f}   ŷ = {y_hat:.4f}   L = {error:.4f}")
            print("--- Rétropropagation ---")
            print(f"dL/dŷ = {grads['dL_dyhat']:.4f}")
            print(f"dŷ/dz = {grads['dyhat_dz']:.4f}")
            print(f"δ     = {grads['delta']:.4f}")
            print(f"dL/dw = {grads['dL_dw']:.4f}")
            print(f"dL/db = {grads['dL_db']:.4f}")

        self.update(grads)

        if verbose:
            print("--- Mise à jour ---")
            print(f"w = {self.w:.4f}   b = {self.b:.4f}")
        return error

    def fit(self, data: list[tuple[float, float]], epochs: int = 100, print_every: int = 10) -> list[float]:
        """
        data   : liste de couples (x, cible)
        epochs : nombre de passages sur l'ensemble des données
        Retourne l'historique de l'erreur moyenne par epoch.
        """
        history = []
        for epoch in range(1, epochs + 1):
            total = sum(self.train_step(x, t) for x, t in data)
            mean_loss = total / len(data)
            history.append(mean_loss)
            if print_every and (epoch % print_every == 0 or epoch == 1):
                print(f"Epoch {epoch:4d} | erreur = {mean_loss:.6f} | w = {self.w:.4f} | b = {self.b:.4f}")
        return history

    def save(self, path: str) -> None:
        """
        Sauvegarde les poids du modèle dans un fichier JSON.

        path : chemin du fichier de destination (ex: "models/perceptron.json")
               (les dossiers parents sont créés automatiquement)
        """
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        data = {
            "w": self.w,
            "b": self.b,
            "lr": self.lr,
            "x_mean": self.x_mean,
            "x_std": self.x_std,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"Modèle sauvegardé dans '{path}' (w = {self.w:.6f}, b = {self.b:.6f})")

    @classmethod
    def load(cls, path: str) -> "Perceptron":
        """
        Charge un modèle précédemment sauvegardé avec save().

        Retourne une nouvelle instance de Perceptron avec les poids chargés.
        Lève FileNotFoundError si le fichier n'existe pas (lancer main.py d'abord).
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Aucun modèle trouvé à '{path}'. Lancez d'abord `python main.py` pour l'entraîner et le sauvegarder."
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model = cls(
            w=data["w"],
            b=data["b"],
            lr=data.get("lr", 0.1),
            x_mean=data.get("x_mean", 0.0),
            x_std=data.get("x_std", 1.0),
        )
        print(f"Modèle chargé depuis '{path}' (w = {model.w:.6f}, b = {model.b:.6f})")
        return model

