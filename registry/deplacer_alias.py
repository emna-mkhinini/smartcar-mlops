import mlflow

from mlflow import MlflowClient


# 1. Connexion a MLflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()


# 2. Retrouver le run essai-2

runs = mlflow.search_runs(
    experiment_names=["smartcar-prediction"],
    filter_string=(
        "tags.mlflow.runName = 'essai-2' "
        "AND attributes.status = 'FINISHED'"
    )
)

runs = runs.dropna(subset=["tags.model_uri"])

if runs.empty:
    raise RuntimeError("Essai-2 introuvable")

model_uri = runs.iloc[0]["tags.model_uri"]


# 3. Enregistrer une nouvelle version

v = mlflow.register_model(
    model_uri,
    "smartcar-model"
)

print("Nouvelle version creee :", v.version)


# 4. Recuperer le champion actuel

actuel = client.get_model_version_by_alias(
    "smartcar-model",
    "champion"
)

print("Champion actuel : version", actuel.version)


# 5. Deplacer l'alias vers la nouvelle version

client.set_registered_model_alias(
    "smartcar-model",
    "champion",
    v.version
)

print(
    "Apres deplacement : champion -> version",
    client.get_model_version_by_alias(
        "smartcar-model", "champion"
    ).version
)


# 6. Remettre l'ancien champion

client.set_registered_model_alias(
    "smartcar-model",
    "champion",
    actuel.version
)

print(
    "Apres retour : champion -> version",
    client.get_model_version_by_alias(
        "smartcar-model", "champion"
    ).version
)