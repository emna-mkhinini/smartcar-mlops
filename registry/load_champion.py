import mlflow
import mlflow.sklearn
import pandas as pd


# 1. Connexion a la base MLflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")


# 2. Charger le modele par son alias

model = mlflow.sklearn.load_model(
    "models:/smartcar-model@champion"
)

print("Modele charge :", type(model).__name__)

print("Variables attendues :",
      list(model.feature_names_in_))


# 3. Creer une nouvelle voiture

voiture = pd.DataFrame([{
    "name": "Hyundai Verna",
    "year": 2018,
    "km_driven": 65000,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner"
}])


# 4. Respecter l'ordre des colonnes

voiture = voiture[list(model.feature_names_in_)]


# 5. Effectuer la prediction

prediction = model.predict(voiture)

print(f"Prix estime : {prediction[0]:,.2f} INR")