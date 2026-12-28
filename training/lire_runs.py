import mlflow

# Configuration de la base MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")


# Fonction pour recuperer les runs
def recuperer_runs():

    runs = mlflow.search_runs(
        experiment_names=["smartcar-prediction"],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.mae ASC"]
    )

    # Garder les runs avec une MAE et un modele sauvegarde
    runs = runs.dropna(
        subset=["metrics.mae", "tags.model_uri"]
    )

    return runs


if __name__ == "__main__":

    runs = recuperer_runs()

    # Colonnes a afficher
    colonnes = [
        "tags.mlflow.runName",
        "params.n_estimators",
        "params.max_depth",
        "metrics.mae",
        "metrics.rmse",
        "metrics.r2"
    ]

    print("===== COMPARAISON DES RUNS =====")

    print(runs[colonnes].to_string(index=False))

    # Selectionner le meilleur run
    meilleur = runs.iloc[0]

    print("\n===== MEILLEUR RUN =====")

    print("Nom :", meilleur["tags.mlflow.runName"])

    print("MAE :", meilleur["metrics.mae"])

    print("RMSE :", meilleur["metrics.rmse"])

    print("R2 :", meilleur["metrics.r2"])

    print("Run ID :", meilleur["run_id"])

    print("Model URI :", meilleur["tags.model_uri"])