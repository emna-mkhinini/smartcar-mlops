# Réflexion sur les essais SmartCar

## Comparaison des modèles

| Essai | Arbres | Profondeur | MAE |
|---|---:|---:|---:|
| 1 | 50 | 5 | 178185.76 |
| 2 | 100 | 10 | 167047.78 |
| 3 | 200 | None | 156462.56 |

## Meilleur modèle

L'essai 3 possède le MAE de validation le plus faible.

## Limites actuelles

- Absence de suivi automatique des expériences.
- Un seul modèle sauvegardé dans model.pkl.
- Difficulté à retrouver les anciens modèles.
- Performances limitées sur certaines voitures coûteuses.

## Solutions MLOps

Git permettra de versionner le code.

MLflow permettra de conserver les paramètres,
les métriques et les modèles de chaque essai.