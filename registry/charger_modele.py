import sys

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

# lire_runs.py est dans training/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from lire_runs import recuperer_runs


# Recuperer les runs tries par MAE
runs = recuperer_runs()

# Recuperer le meilleur run
meilleur = runs.iloc[0]

model_uri = meilleur["tags.model_uri"]

print("Meilleur run :", meilleur["tags.mlflow.runName"])
print("Model URI :", model_uri)


# Charger le modele depuis MLflow
model = mlflow.sklearn.load_model(model_uri)

print("Modele recharge avec succes")
print("Type :", type(model).__name__)
print("Nombre de features :", model.n_features_in_)


# Nouvelle voiture
voiture = pd.DataFrame([{
    "name": "Hyundai Verna",
    "year": 2018,
    "km_driven": 65000,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner"
}])


# Effectuer une prediction
prediction = model.predict(voiture)

print(f"Prix estime : {prediction[0]:,.2f} INR")