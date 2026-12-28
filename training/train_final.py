import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Recuperer les donnees deja preparees
from train_mlflow import (
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor
)

from lire_runs import recuperer_runs


# 1. Recuperer le meilleur run

runs = recuperer_runs()

if runs.empty:
    raise RuntimeError("Aucun run valide trouve")

meilleur = runs.iloc[0]

n_estimators = int(meilleur["params.n_estimators"])

depth = meilleur["params.max_depth"]

max_depth = None if str(depth) == "None" else int(depth)

print("Meilleur essai :", meilleur["tags.mlflow.runName"])
print("Nombre d'arbres :", n_estimators)
print("Max depth :", max_depth)


# 2. Configuration MLflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("smartcar-final")


# 3. Entrainement du modele final

with mlflow.start_run(run_name="modele-final"):

    model = Pipeline([
        ("preprocessing", clone(preprocessor)),

        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=2
        ))
    ])

    model.fit(X_train, y_train)


    # 4. Evaluation finale

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)


    # 5. Enregistrer les parametres

    mlflow.log_params({
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "random_state": 42,
        "train_size": len(X_train),
        "test_size": len(X_test)
    })


    # 6. Enregistrer les metriques finales

    mlflow.log_metrics({
        "test_mae": mae,
        "test_rmse": rmse,
        "test_r2": r2
    })


    # 7. Conserver le lien avec le meilleur essai

    mlflow.set_tag(
        "source_run_id",
        meilleur["run_id"]
    )


    # 8. Sauvegarder le modele final

    model_info = mlflow.sklearn.log_model(
        model,
        name="model",
        serialization_format="cloudpickle",
        input_example=X_train.head(5)
    )

    mlflow.set_tag("model_uri", model_info.model_uri)


    # 9. Afficher les resultats

    print("\n===== MODELE FINAL =====")

    print(f"MAE : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2 : {r2:.4f}")

    print("Model URI :", model_info.model_uri)

    print("Modele final enregistre avec succes")