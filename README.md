# Perceptron from Scratch (Python pur)

Implementation pedagogique d'un **perceptron a une seule entree** avec fonction d'activation sigmoide et retropropagation manuelle. Le coeur du projet n'utilise aucune bibliotheque de machine learning (pas de NumPy, pas de PyTorch) : uniquement la bibliotheque standard Python (`math`, `json`, `os`, `random`).

![Diagramme d'un perceptron simple](assets/img/perceptron.jpeg)

---

## Sommaire

- [Objectifs pedagogiques](#objectifs-pedagogiques)
- [Parcours d'apprentissage recommande](#parcours-dapprentissage-recommande)
- [Prerequis et installation](#prerequis-et-installation)
- [Structure du projet](#structure-du-projet)
- [Demarrage rapide](#demarrage-rapide)
- [Notebook interactif](#notebook-interactif)
- [Formulation mathematique](#formulation-mathematique)
- [Reference de l'API](#reference-de-lapi)
- [Pourquoi la normalisation est indispensable](#pourquoi-la-normalisation-est-indispensable)
- [Resultat attendu](#resultat-attendu)
- [Format du modele sauvegarde](#format-du-modele-sauvegarde)
- [Contribuer](#contribuer)
- [Licence](#licence)

---

## Objectifs pedagogiques

Ce depot permet de comprendre et de manipuler pas a pas les mecanismes fondamentaux d'un neurone artificiel :

1. **Propagation avant (forward pass)** : combinaison lineaire suivie d'une activation sigmoide.
2. **Fonction de cout (loss)** : mesure de l'erreur quadratique entre la prediction et la cible.
3. **Retropropagation (backpropagation)** : calcul manuel des gradients par la regle de la chaine.
4. **Descente de gradient** : mise a jour iterative du poids `w` et du biais `b`.
5. **Normalisation des donnees** : prevention de la saturation de la sigmoide (vanishing gradient).
6. **Persistance du modele** : sauvegarde et rechargement des parametres au format JSON.

---

## Parcours d'apprentissage recommande

Si vous decouvrez les reseaux de neurones, suivez cet ordre :

1. **Lire le modele mathematique** dans la section [Formulation mathematique](#formulation-mathematique) ci-dessous.
2. **Inspecter l'implementation** dans `tools/perceptron.py` (environ 180 lignes commentees).
3. **Executer l'entrainement** avec `python main.py` pour observer une etape detaillee, la convergence et la sauvegarde du modele.
4. **Tester l'inference** avec `python app.py` pour charger le modele sauvegarde et predire de nouvelles valeurs.
5. **Explorer les visualisations** dans `perceptron.ipynb` pour voir la courbe d'erreur, l'evolution de la sigmoide et l'impact de la normalisation.

---

## Prerequis et installation

- **Python >= 3.10** (utilise les annotations de types natives `tuple[float, float]`, `list[...]`).
- **Scripts Python (`main.py`, `app.py`)** : aucune dependance externe.
- **Notebook (`perceptron.ipynb`)** : necessite `matplotlib` et un environnement Jupyter (JupyterLab, Jupyter Notebook ou l'extension Jupyter de VS Code).

### Cloner le depot

```bash
git clone https://github.com/Ayoub-BOUCHACHIA/perceptron.git
cd perceptron
```

### Installer les dependances optionnelles (pour le notebook uniquement)

```bash
python -m venv .venv
source .venv/bin/activate  # Sous Windows : .venv\Scripts\activate
pip install matplotlib jupyter
```

---

## Structure du projet

```text
perceptron/
├── assets/
│   └── img/
│       └── perceptron.jpeg   # Schema du perceptron
├── tools/
│   ├── __init__.py
│   └── perceptron.py         # Classe Perceptron (forward, backward, fit, save, load)
├── models/                   # Genere a l'execution (ignore par git)
│   └── perceptron.json       # Poids et statistiques de normalisation sauvegardes
├── main.py                   # Demonstration, entrainement et sauvegarde du modele
├── app.py                    # Chargement du modele et predictions (inference)
├── perceptron.ipynb          # Notebook pedagogique avec visualisations matplotlib
├── CONTRIBUTING.md           # Guide de contribution
├── LICENSE                   # Licence MIT
├── .gitignore
└── README.md
```

---

## Demarrage rapide

### 1. Entrainer et sauvegarder le modele

```bash
python main.py
```

Le script execute quatre etapes :
- Une etape unique detaillee (propagation avant, gradients, mise a jour).
- Un entrainement sur un seul exemple (500 epochs).
- Un entrainement complet sur le jeu de donnees de temperature (1000 epochs) avec normalisation.
- La sauvegarde du modele dans `models/perceptron.json`.

### 2. Charger le modele et faire des predictions

```bash
python app.py
```

Le script recharge `models/perceptron.json` et evalue le modele sur les donnees connues ainsi que sur de nouvelles temperatures (`0`, `30`, `60`, `90`, `150` °C).

### Jeu de donnees d'exemple

Probleme de classification binaire : a partir de la temperature en °C, predire si l'eau bout (`1`) ou non (`0`).

```python
data = [(20, 0), (50, 0), (85, 0), (100, 1), (110, 1), (120, 1)]
```

---

## Notebook interactif

Le fichier `perceptron.ipynb` propose une approche visuelle pas a pas :

- Courbe de la sigmoide et de sa derivee.
- Visualisation du jeu de donnees de temperature.
- Courbe d'apprentissage (evolution de l'erreur au fil des epochs).
- Evolution de la sigmoide pendant l'entrainement.
- Frontiere de decision finale.
- Demonstration visuelle de la non-convergence sans normalisation.
- Predictions sur de nouvelles valeurs et sauvegarde/chargement.

Pour l'ouvrir :

```bash
jupyter notebook perceptron.ipynb
```

---

## Formulation mathematique

```text
z     = w * x_norm + b        (propagation avant)
y_hat = sigma(z) = 1 / (1 + e^(-z))
L     = 0.5 * (y_hat - t)^2   (erreur quadratique)

delta = (y_hat - t) * y_hat * (1 - y_hat)   (retropropagation, regle de la chaine)
dL/dw = delta * x_norm
dL/db = delta

w    <- w - lr * dL/dw        (descente de gradient)
b    <- b - lr * dL/db
```

Ou `x_norm = (x - x_mean) / x_std`, `t` est la cible attendue (`0` ou `1`) et `lr` est le taux d'apprentissage.

---

## Reference de l'API

```python
from tools.perceptron import Perceptron, sigmoid, loss

# Creation avec normalisation automatique des entrees (recommande)
data = [(20, 0), (50, 0), (85, 0), (100, 1), (110, 1), (120, 1)]
p = Perceptron.from_data(data, lr=0.5, seed=42)

# Entrainement
history = p.fit(data, epochs=1000, print_every=250)  # retourne l'historique des pertes

# Prediction (x en valeur brute, la normalisation est interne)
y_hat = p.predict(95)
z, y_hat = p.forward(95)

# Une seule etape d'apprentissage detaillee
p.train_step(x=95, target=1, verbose=True)

# Sauvegarde et rechargement (JSON)
p.save("models/perceptron.json")
p2 = Perceptron.load("models/perceptron.json")
```

| Methode | Description |
| --- | --- |
| `Perceptron(w, b, lr, seed, x_mean, x_std)` | Constructeur manuel |
| `Perceptron.from_data(data, **kwargs)` | Constructeur avec normalisation automatique (moyenne et ecart-type) |
| `forward(x)` | Propagation avant, retourne `(z, y_hat)` |
| `predict(x)` | Retourne la probabilite predite `y_hat` |
| `backward(x, y_hat, target)` | Calcule les gradients par la regle de la chaine |
| `update(grads)` | Applique une mise a jour par descente de gradient |
| `train_step(x, target, verbose)` | Execute une etape complete et retourne l'erreur avant mise a jour |
| `fit(data, epochs, print_every)` | Entrainement complet, retourne l'historique de l'erreur moyenne par epoch |
| `save(path)` | Sauvegarde les poids et les statistiques de normalisation en JSON |
| `Perceptron.load(path)` | Recharge un modele sauvegarde depuis un fichier JSON |

---

## Pourquoi la normalisation est indispensable

Sans normalisation, avec des entrees de grande amplitude (par exemple des temperatures entre 20 et 120) :

```text
z = w * x + b = 0.5 * 50 = 25   ->   sigma(25) ~= 1.0000   (sigmoide saturee)
sigma'(z) = y_hat * (1 - y_hat) ~= 0   ->   delta = 0      (gradient nul)
-> w et b n'evoluent plus, l'erreur reste bloquee
```

Ce phenomene est le **vanishing gradient** (disparition du gradient) de la sigmoide. La methode `Perceptron.from_data()` calcule `x_mean` et `x_std` pour standardiser les entrees (`x_norm = (x - mean) / std`), ce qui maintient `z` dans une zone ou la sigmoide conserve un gradient exploitable. Les statistiques de normalisation etant sauvegardees avec le modele, `predict()` accepte toujours des valeurs brutes.

---

## Resultat attendu

```text
Epoch 1000 | erreur = 0.002716 | w = 9.0493 | b = -2.9552
x = 20 | cible = 0 | prediction = 0.000
x = 85 | cible = 0 | prediction = 0.132
x = 100 | cible = 1 | prediction = 0.878
x = 120 | cible = 1 | prediction = 0.999
```

Le modele apprend une frontiere de decision autour de 95 °C, coherente avec les donnees fournies.

---

## Format du modele sauvegarde

Exemple de contenu genere dans `models/perceptron.json` :

```json
{
  "w": 9.049301774903173,
  "b": -2.9552332515814266,
  "lr": 0.5,
  "x_mean": 80.83333333333333,
  "x_std": 35.16824641001532
}
```

---

## Contribuer

Les contributions pedagogiques, corrections et ameliorations sont les bienvenues. Consultez le fichier [CONTRIBUTING.md](CONTRIBUTING.md) pour connaitre les conventions du projet.

---

## Licence

Ce projet est distribue sous licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus de details.
