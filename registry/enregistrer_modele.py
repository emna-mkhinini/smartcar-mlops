"""Entrainer le meilleur essai et l'enregistrer sur le serveur MLflow.

Lance automatiquement par docker-compose (service « entrainement »).
Si un champion existe deja, le script ne fait rien ; --force cree une
nouvelle version.
"""

import os
import sys

from pathlib import Path

import mlflow
import mlflow.sklearn

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from modele import (
    ESSAIS,
    MEILLEUR_ESSAI,
    charger_donnees,
    creer_modele,
    decouper
)


NOM = "smartcar-model"

mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
)

client = MlflowClient()


# 1. Un champion existe-t-il deja ?

if "--force" not in sys.argv:

    try:
        actuel = client.get_model_version_by_alias(NOM, "champion")

    except MlflowException as erreur:
        # Modele ou alias absent : c'est le premier demarrage.
        # Toute autre erreur (serveur injoignable...) doit rester visible.
        if erreur.error_code not in (
            "RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"
        ):
            raise

    else:
        print("Champion deja present : version", actuel.version)
        sys.exit(0)


# 2. Entrainer et evaluer

X_train, X_test, y_train, y_test = decouper(*charger_donnees())

model = creer_modele(**ESSAIS[MEILLEUR_ESSAI])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# 3. Enregistrer le run et le modele

mlflow.set_experiment("smartcar-docker")

with mlflow.start_run(run_name=MEILLEUR_ESSAI):

    mlflow.log_params(ESSAIS[MEILLEUR_ESSAI])

    mlflow.log_metrics({
        "test_mae": mean_absolute_error(y_test, y_pred),
        "test_r2": r2_score(y_test, y_pred)
    })

    info = mlflow.sklearn.log_model(
        model,
        name="model",
        registered_model_name=NOM,
        serialization_format="cloudpickle",
        input_example=X_train.head(5)
    )


# 4. Poser l'alias champion sur cette version

client.set_registered_model_alias(
    NOM, "champion", info.registered_model_version
)

print("Alias champion -> version", info.registered_model_version)
