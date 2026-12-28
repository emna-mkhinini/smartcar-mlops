import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone

from train_mlflow import (
    X_fit,
    X_val,
    y_fit,
    y_val,
    preprocessor
)


# Configuration MLflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("smartcar-prediction")


# Activer l'enregistrement automatique

mlflow.sklearn.autolog(
    serialization_format="cloudpickle"
)


# Creer un nouveau run

with mlflow.start_run(run_name="essai-auto"):

    model = Pipeline([
        ("preprocessing", clone(preprocessor)),

        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=4,
            random_state=42,
            n_jobs=2
        ))
    ])


    # Entrainement

    model.fit(X_fit, y_fit)


    # Evaluation

    score = model.score(X_val, y_val)

    print("===== AUTOLOG =====")

    print("R2 validation :", score)

    print("Enregistrement automatique termine")