import mlflow

from mlflow import MlflowClient


# 1. Connexion a la base MLflow du TP3

mlflow.set_tracking_uri("sqlite:///mlflow.db")


# 2. Retrouver le meilleur run

runs = mlflow.search_runs(
    experiment_names=["smartcar-prediction"],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.mae ASC"]
)

# Garder les runs avec une MAE et un modele sauvegarde

runs = runs.dropna(
    subset=["metrics.mae", "tags.model_uri"]
)

if runs.empty:
    raise RuntimeError("Aucun run valide trouve")


# 3. Selectionner le meilleur run

best = runs.iloc[0]

run_id = best["run_id"]

model_uri = best["tags.model_uri"]

print("Meilleur run :", best["tags.mlflow.runName"])

print("Run ID :", run_id)

print("Model URI :", model_uri)


# 4. Enregistrer le modele dans le Registry

result = mlflow.register_model(
    model_uri,
    "smartcar-model"
)

print(
    "Modele enregistre : smartcar-model | version",
    result.version
)


# 5. Attribuer l'alias champion

client = MlflowClient()

client.set_registered_model_alias(
    "smartcar-model",
    "champion",
    result.version
)

print("Alias champion -> version", result.version)