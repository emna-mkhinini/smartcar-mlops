"""Entrainer le modele dans la CI, sans serveur MLflow, et l'ecrire dans api/model.

Le script echoue (code de sortie 1) si le modele est moins bon que les seuils :
la chaine s'arrete et aucune image n'est publiee.
"""

import shutil
import sys

from pathlib import Path

import mlflow.sklearn

from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "training"))

from modele import (
    ESSAIS,
    MEILLEUR_ESSAI,
    charger_donnees,
    creer_modele,
    decouper
)


MAE_MAX = 130_000   # INR
R2_MIN = 0.60

X_train, X_test, y_train, y_test = decouper(*charger_donnees())

model = creer_modele(**ESSAIS[MEILLEUR_ESSAI])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"{MEILLEUR_ESSAI} | MAE test : {mae:.0f} INR | R2 test : {r2:.3f}")

if mae > MAE_MAX or r2 < R2_MIN:
    sys.exit(f"Modele refuse : il faut MAE <= {MAE_MAX} et R2 >= {R2_MIN}")

DOSSIER = ROOT / "api" / "model"

# save_model refuse un dossier non vide (deuxieme build Jenkins)
shutil.rmtree(DOSSIER, ignore_errors=True)

mlflow.sklearn.save_model(
    model,
    DOSSIER,
    serialization_format="cloudpickle"
)

print("Modele ecrit dans api/model/")
