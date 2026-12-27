# SmartCar MLOps

## Description

Projet MLOps de prédiction du prix des voitures
d'occasion à l'aide du Machine Learning.

## Informations

- Module : MLOps
- Établissement : École Polytechnique de Sousse
- Enseignant : Bilel Amdouni
- Année universitaire : 2026-2027

## Dataset

Vehicle Dataset from CarDekho - Kaggle

https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Fichier : data/car_data.csv

- Données initiales : 4340 observations
- Après nettoyage : 3577 observations
- Features : 7
- Target : selling_price
- Devise : INR

## Modèle

- RandomForestRegressor
- OneHotEncoder
- ColumnTransformer
- Pipeline Scikit-learn

## Résultats de validation

| Essai | MAE | RMSE | R2 |
|---|---:|---:|---:|
| 1 | 178185.76 | 447051.75 | 0.3486 |
| 2 | 167047.78 | 447523.45 | 0.3472 |
| 3 | 156462.56 | 447001.99 | 0.3488 |

Meilleur modèle : Essai 3 selon le MAE.

## Chaîne MLOps

Dataset -> Machine Learning -> MLflow
-> Model Registry -> FastAPI -> Docker
-> CI/CD -> Kubernetes

## Technologies

Python, Scikit-learn, Git, GitHub, MLflow,
FastAPI, Docker, GitHub Actions, Jenkins
et Kubernetes.

## Avancement

- [x] TP1 : Machine Learning
- [ ] TP2 : Git et GitHub
- [ ] TP3 : MLflow
- [ ] TP4 : Registry et FastAPI
- [ ] TP5 : Docker et Docker Compose
- [ ] TP6 : CI/CD
- [ ] TP7 : Kubernetes