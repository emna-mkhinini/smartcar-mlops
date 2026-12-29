"""Enregistrer le champion en local (mlflow.db), sans serveur MLflow.

Meme travail que enregistrer_modele.py, mais dans la base locale du projet.
A lancer depuis la racine : python registry/enregistrer_local.py
"""

import os
import runpy

from pathlib import Path


# enregistrer_modele.py lit cette variable pour savoir ou enregistrer
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlflow.db"

runpy.run_path(str(Path(__file__).with_name("enregistrer_modele.py")))
