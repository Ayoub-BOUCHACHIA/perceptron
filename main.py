from tools.perceptron import Perceptron, loss

def main() -> None:
    # Partie 1 : l'exemple chiffré détaillé (x=2, w=0.5, b=0, t=1, η=0.1)
    print("=" * 50)
    print("EXEMPLE : une seule étape, détaillée")
    print("=" * 50)
    p = Perceptron(w=0.5, b=0.0, lr=0.1)
    p.train_step(x=2.0, target=1.0, verbose=True)

    z, y_hat = p.forward(2.0)
    print(f"Nouvelle sortie : ŷ = {y_hat:.4f}  (L = {loss(y_hat, 1.0):.4f})")

    # Partie 2 : entraînement complet sur plusieurs étapes
    print()
    print("=" * 50)
    print("ENTRAÎNEMENT : même exemple, 500 epochs")
    print("=" * 50)
    p = Perceptron(w=0.5, b=0.0, lr=0.1)
    p.fit(data=[(2.0, 1.0)], epochs=500, print_every=100)
    print(f"Prédiction finale pour x=2 : {p.predict(2.0):.4f} (cible = 1)")

    # Partie 3 : plusieurs exemples (apprendre un seuil : x > 0 -> 1, sinon 0)
    print()
    print("=" * 50)
    print("ENTRAÎNEMENT : plusieurs exemples, init. aléatoire")
    print("=" * 50)
    data = [(-2, 0), (-1, 0), (1, 1), (2, 1)]
    p = Perceptron(lr=0.5, seed=42)
    p.fit(data, epochs=1000, print_every=250)
    for x, t in data:
        print(f"x = {x:>2} | cible = {t} | prédiction = {p.predict(x):.3f}")

    # Partie 4 : sauvegarde du modèle entraîné (chargement dans app.py)
    print()
    print("=" * 50)
    print("SAUVEGARDE DU MODÈLE")
    print("=" * 50)
    p.save("models/perceptron.json")


if __name__ == "__main__":
    main()
