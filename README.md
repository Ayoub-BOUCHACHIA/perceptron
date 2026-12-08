# Perceptron from scratch (Python pur)

Implémentation pédagogique d'un **perceptron à une seule entrée** avec sigmoïde et
rétropropagation manuelle (aucune librairie ML : pas de NumPy, pas de PyTorch —
juste la bibliothèque standard `math`).

![Diagramme d'un perceptron simple](assets/img/perceptron.jpeg)

## Le modèle

```
z    = w · x_norm + b        (propagation avant)
ŷ    = σ(z) = 1 / (1 + e^-z)
L    = ½ (ŷ - t)²            (erreur quadratique)

δ    = (ŷ - t) · ŷ(1 - ŷ)    (rétropropagation, règle de la chaîne)
dL/dw = δ · x_norm
dL/db = δ

w   ← w - η · dL/dw          (descente de gradient)
b   ← b - η · dL/db
```

## Structure du projet

```
IA/
├── main.py                  # Entraînement + sauvegarde du modèle
├── app.py                   # Chargement du modèle + prédictions (inférence)
├── tools/
│   ├── __init__.py
│   └── perceptron.py        # Classe Perceptron (forward, backward, fit, save, load)
├── models/                  # Modèle sauvegardé (ignoré par git)
│   └── perceptron.json
├── .gitignore
└── README.md
```

## Utilisation

```bash
# 1. Entraîner le modèle et le sauvegarder dans models/perceptron.json
python main.py

# 2. Charger le modèle et faire des prédictions
python app.py
```

### Exemple de données (dans `main.py`)

Température en °C → l'eau bout-elle ?

```python
data = [(20, 0), (50, 0), (85, 0), (100, 1), (110, 1), (120, 1)]
```

## API du Perceptron

```python
from tools.perceptron import Perceptron, sigmoid, loss

# Création avec normalisation automatique des entrées (recommandé)
data = [(20, 0), (50, 0), (85, 0), (100, 1), (110, 1), (120, 1)]
p = Perceptron.from_data(data, lr=0.5, seed=42)

# Entraînement
history = p.fit(data, epochs=1000, print_every=250)   # retourne l'historique de l'erreur

# Prédiction (x en valeur brute, la normalisation est interne)
y_hat = p.predict(95)        # ex: 0.61
z, y_hat = p.forward(95)

# Une seule étape d'apprentissage, détaillée
p.train_step(x=95, target=1, verbose=True)

# Sauvegarde / chargement (JSON)
p.save("models/perceptron.json")
p2 = Perceptron.load("models/perceptron.json")
```

| Méthode | Description |
|---|---|
| `Perceptron(w, b, lr, seed)` | constructeur manuel |
| `Perceptron.from_data(data, ...)` | constructeur + normalisation auto (moyenne/écart-type) |
| `forward(x)` | propagation avant → `(z, ŷ)` |
| `predict(x)` | → `ŷ` |
| `backward(x, y_hat, target)` | gradients (règle de la chaîne) |
| `train_step(x, target, verbose)` | une étape complète → erreur |
| `fit(data, epochs, print_every)` | entraînement complet → historique des pertes |
| `save(path)` | sauvegarde JSON (poids + normalisation) |
| `Perceptron.load(path)` | recharge un modèle sauvegardé |

## Pourquoi la normalisation est indispensable

Sans normalisation, avec des entrées grandes (ex: températures 20–120) :

```
z = w·x + b = 0.5 × 50 = 25   →   σ(25) ≈ 1.0000   (sigmoïde SATURÉE)
σ'(z) = ŷ(1-ŷ) ≈ 0           →   δ = 0            (gradient NUL)
→ w et b ne bougent jamais, l'erreur reste bloquée
```

C'est le **vanishing gradient** de la sigmoïde. `Perceptron.from_data()` calcule
`x_mean` et `x_std` pour standardiser les entrées (`x_norm = (x - mean) / std`),
ce qui garde `z` dans une zone où la sigmoïde a un gradient utile. Les stats de
normalisation sont sauvegardées avec le modèle, donc `predict()` accepte toujours
des valeurs brutes.

## Résultat obtenu

```
Epoch 1000 | erreur = 0.002716 | w = 9.0493 | b = -2.9552
x =  20 | cible = 0 | prédiction = 0.000   ✓
x =  85 | cible = 0 | prédiction = 0.132   ✓
x = 100 | cible = 1 | prédiction = 0.878   ✓
x = 120 | cible = 1 | prédiction = 0.999   ✓
```

Le modèle apprend un seuil autour de ~95 °C — cohérent avec l'ébullition de l'eau.

## Fichier modèle (`models/perceptron.json`)

```json
{
  "w": 9.049301774903173,
  "b": -2.9552332515814266,
  "lr": 0.5,
  "x_mean": 80.83333333333333,
  "x_std": 35.16824641001532
}
```

## Prérequis

- Python ≥ 3.10 (type hints `tuple[float, float]`, `list[...]`)
- Aucune dépendance externe
