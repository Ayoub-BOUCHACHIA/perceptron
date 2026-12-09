# Contribuer

Merci de votre interet pour ce projet pedagogique. Les contributions visant a ameliorer la clarte du code, la documentation ou les supports d'apprentissage sont les bienvenues.

## Principes du projet

- **Zero dependance externe pour le coeur** : le module `tools/perceptron.py` ainsi que `main.py` et `app.py` doivent rester ecrits en Python pur (bibliotheque standard uniquement).
- **Lisibilite avant tout** : ce depot est concu pour des apprenants. Privilegiez un code simple, explicite et bien documente plutot que des optimisations complexes.
- **Compatibilite Python** : le code doit rester compatible avec Python 3.10 et versions ulterieures.

## Comment contribuer

1. **Signaler un probleme ou proposer une idee**
   Ouvrez une issue en decrivant clairement le contexte, le comportement observe (ou l'amelioration souhaitee) et les etapes pour reproduire si applicable.

2. **Proposer une modification (Pull Request)**
   - Forkez le depot et creez une branche dediee a partir de `main`.
   - Effectuez vos modifications en restant concentre sur un seul sujet par Pull Request.
   - Verifiez que `python main.py` et `python app.py` s'executent sans erreur.
   - Si vous modifiez `perceptron.ipynb`, assurez-vous que toutes les cellules s'executent dans l'ordre sans erreur.
   - Redigez une description claire de vos changements lors de l'ouverture de la Pull Request.

## Style de code

- Respecter la PEP 8.
- Ajouter des annotations de types (type hints) sur les nouvelles fonctions et methodes.
- Rediger les docstrings et commentaires en francais, de maniere claire et concise.
