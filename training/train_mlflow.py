# ==========================================
# 1. Importation des bibliothèques
# ==========================================

import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from modele import (
    ESSAIS,
    FEATURES,
    charger_donnees,
    creer_modele,
    creer_preprocesseur,
    decouper
)


# ==========================================
# 2. Charger, nettoyer et découper les données
# ==========================================

X, y = charger_donnees()

print("Dataset nettoye :", X.shape)

# Test : garde pour l'evaluation finale (train_final.py)
X_train, X_test, y_train, y_test = decouper(X, y)

# Validation : sert a comparer les essais entre eux
X_fit, X_val, y_fit, y_val = decouper(X_train, y_train)

# Utilise aussi par train_autolog.py
preprocessor = creer_preprocesseur()


# ==========================================
# 3. Configuration MLflow
# ==========================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("smartcar-prediction")


# ==========================================
# 4. Fonction d'entraînement
# ==========================================

def entrainer_modele(run_name):

    reglages = ESSAIS[run_name]

    with mlflow.start_run(run_name=run_name) as run:

        # Entraînement

        model = creer_modele(**reglages)

        model.fit(X_fit, y_fit)

        # Prédiction et métriques

        y_pred = model.predict(X_val)

        mae = mean_absolute_error(y_val, y_pred)

        rmse = np.sqrt(mean_squared_error(y_val, y_pred))

        r2 = r2_score(y_val, y_pred)

        # Enregistrer les paramètres

        mlflow.log_params({
            **reglages,
            "random_state": 42,
            "n_jobs": 2,
            "n_features": len(FEATURES),
            "features": ", ".join(FEATURES),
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
# 5. Exécuter les essais
# ==========================================

if __name__ == "__main__":

    for nom in ESSAIS:
        entrainer_modele(nom)

    print("\nLes", len(ESSAIS), "essais sont termines.")
