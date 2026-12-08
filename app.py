"""
Application : charge le modèle entraîné (models/perceptron.json) et fait des prédictions.

Lancer d'abord main.py pour entraîner et sauvegarder le modèle, puis :
    python app.py
"""

from tools.perceptron import Perceptron

MODEL_PATH = "models/perceptron.json"


def main() -> None:
    # Chargement du modèle sauvegardé
    print("=" * 50)
    print("CHARGEMENT DU MODÈLE ENTRAÎNÉ")
    print("=" * 50)
    p = Perceptron.load(MODEL_PATH)

    # Prédictions sur les données d'entraînement (vérification)
    print()
    print("Prédictions sur les données connues :")
    data = [(-2, 0), (-1, 0), (1, 1), (2, 1)]
    for x, t in data:
        print(f"x = {x:>2} | cible = {t} | prédiction = {p.predict(x):.3f}")

    # Prédictions sur de nouvelles valeurs
    print()
    print("Prédictions sur de nouvelles valeurs :")
    for x in [-3.0, -0.5, 0.5, 3.0]:
        y_hat = p.predict(x)
        classe = 1 if y_hat >= 0.5 else 0
        print(f"x = {x:>4} | ŷ = {y_hat:.4f} | classe = {classe}")


if __name__ == "__main__":
    main()
