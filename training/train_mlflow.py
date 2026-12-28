# ==========================================
# 1. Importation des bibliothèques
# ==========================================

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 2. Charger et nettoyer les données
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "car_data.csv")

df = df.drop_duplicates().dropna().reset_index(drop=True)

print("Dataset nettoye :", df.shape)


# ==========================================
# 3. Features et Target
# ==========================================

features = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

X = df[features]

y = df["selling_price"]


# ==========================================
# 4. Train / Validation / Test
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 5. Préprocesseur
# ==========================================

categorical_features = [
    "name",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

numerical_features = [
    "year",
    "km_driven"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "num",
            "passthrough",
            numerical_features
        )
    ]
)


# ==========================================
# 6. Configuration MLflow
# ==========================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("smartcar-prediction")


# ==========================================
# 7. Fonction d'entraînement
# ==========================================

def entrainer_modele(run_name, n_estimators, max_depth):

    with mlflow.start_run(run_name=run_name) as run:

        # Création du modèle

        model = Pipeline(
            steps=[
                ("preprocessing", clone(preprocessor)),

                ("model", RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=42,
                    n_jobs=2
                ))
            ]
        )

        # Entraînement

        model.fit(X_fit, y_fit)

        # Prédiction

        y_pred = model.predict(X_val)

        # Calcul des métriques

        mae = mean_absolute_error(y_val, y_pred)

        rmse = np.sqrt(
            mean_squared_error(y_val, y_pred)
        )

        r2 = r2_score(y_val, y_pred)


        # Enregistrer les paramètres

        mlflow.log_params({
            "algorithm": "RandomForestRegressor",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "random_state": 42,
            "n_jobs": 2,
            "n_features": len(features),
            "features": ", ".join(features),
            "train_size": len(X_fit),
            "validation_size": len(X_val)
        })


        # Enregistrer les métriques

        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })


        # Enregistrer le modèle

        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle",
            input_example=X_fit.head(5)
        )

        mlflow.set_tag("model_uri", model_info.model_uri)


        # Afficher les résultats

        print("\n============================")
        print("Run :", run_name)
        print("MAE :", round(mae, 4))
        print("RMSE :", round(rmse, 4))
        print("R2 :", round(r2, 4))
        print("Run ID :", run.info.run_id)
        print("Model URI :", model_info.model_uri)
        print("============================")


# ==========================================
# 8. Exécuter les trois essais
# ==========================================

if __name__ == "__main__":

    entrainer_modele("essai-1", 50, 5)

    entrainer_modele("essai-2", 100, 10)

    entrainer_modele("essai-3", 200, None)

    print("\nLes trois essais sont termines.")