"""Copier le champion du Registry local dans api/model, pour l'image Docker."""

import shutil

from pathlib import Path

import mlflow
import mlflow.sklearn


DOSSIER = Path(__file__).resolve().parent.parent / "api" / "model"

mlflow.set_tracking_uri("sqlite:///mlflow.db")

model = mlflow.sklearn.load_model("models:/smartcar-model@champion")

# save_model refuse un dossier non vide
shutil.rmtree(DOSSIER, ignore_errors=True)

mlflow.sklearn.save_model(
    model,
    DOSSIER,
    serialization_format="cloudpickle"
)

print("Champion exporte dans api/model/")
