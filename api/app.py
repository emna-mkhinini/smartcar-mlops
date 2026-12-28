# ===== 1. Importer les bibliotheques =====

import os

from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# ===== 2. Creer l'application FastAPI =====

app = FastAPI(
    title="SmartCar API",
    description="API de prediction du prix des voitures",
    version="1.0.0"
)


# ===== 3. Charger le champion une seule fois, au demarrage =====

# Les adresses viennent des variables d'environnement : le meme code
# fonctionne sur le poste, dans un conteneur, avec Compose et Kubernetes.

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

MODEL_URI = os.getenv("MODEL_URI", "models:/smartcar-model@champion")

mlflow.set_tracking_uri(TRACKING_URI)

model = mlflow.sklearn.load_model(MODEL_URI)

print(f"Modele charge depuis : {MODEL_URI}")


# ===== 4. Valider les donnees =====

class Voiture(BaseModel):

    name: str = Field(min_length=1)

    year: int = Field(ge=1900, le=2026)

    km_driven: int = Field(ge=0)

    fuel: Literal[
        "Diesel",
        "Petrol",
        "CNG",
        "LPG",
        "Electric"
    ]

    seller_type: Literal[
        "Individual",
        "Dealer",
        "Trustmark Dealer"
    ]

    transmission: Literal[
        "Manual",
        "Automatic"
    ]

    owner: Literal[
        "First Owner",
        "Second Owner",
        "Third Owner",
        "Fourth & Above Owner",
        "Test Drive Car"
    ]


# ===== 5. Route GET /health =====

@app.get("/health")
def health():

    return {"status": "ok"}


# ===== 6. Route POST /predict =====

@app.post("/predict")
def predict(voiture: Voiture):

    # Transformer le JSON en DataFrame
    ligne = pd.DataFrame([
        voiture.model_dump()
    ])

    # Respecter l'ordre des colonnes
    ligne = ligne[list(model.feature_names_in_)]

    # Predire le prix
    resultat = float(model.predict(ligne)[0])

    # Retourner la reponse JSON
    return {
        "predicted_price": round(resultat, 2),
        "currency": "INR"
    }