"""Donnees et modeles SmartCar, partages par tous les scripts d'entrainement.

Importer ce fichier ne lance rien et ne se connecte pas a MLflow.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent.parent

CIBLE = "selling_price"

FEATURES = [
    "name", "year", "km_driven", "fuel",
    "seller_type", "transmission", "owner"
]

ALGORITHMES = {
    "RandomForestRegressor": RandomForestRegressor,
    "ExtraTreesRegressor": ExtraTreesRegressor,
}

# Reglages de chaque essai compare dans MLflow.
# mots_du_nom : decouper "Maruti Swift VDI" en mots au lieu d'une seule categorie
# log_prix    : apprendre log(prix), car quelques voitures sont tres cheres
ESSAIS = {
    "essai-1": dict(algorithm="RandomForestRegressor", n_estimators=50,
                    max_depth=5, max_features=1.0,
                    mots_du_nom=False, log_prix=False),
    "essai-2": dict(algorithm="RandomForestRegressor", n_estimators=100,
                    max_depth=10, max_features=1.0,
                    mots_du_nom=False, log_prix=False),
    "essai-3": dict(algorithm="RandomForestRegressor", n_estimators=200,
                    max_depth=None, max_features=1.0,
                    mots_du_nom=False, log_prix=False),
    "essai-4": dict(algorithm="RandomForestRegressor", n_estimators=200,
                    max_depth=None, max_features=0.3,
                    mots_du_nom=True, log_prix=True),
    "essai-5": dict(algorithm="ExtraTreesRegressor", n_estimators=200,
                    max_depth=None, max_features=0.3,
                    mots_du_nom=True, log_prix=True),
}

# Essai retenu : plus petite MAE de validation (voir docs/REFLEXION.md)
MEILLEUR_ESSAI = "essai-5"


def charger_donnees():
    """Lire le CSV, retirer doublons et valeurs manquantes, renvoyer X et y."""

    df = pd.read_csv(ROOT / "data" / "car_data.csv")

    df = df.drop_duplicates().dropna().reset_index(drop=True)

    return df[FEATURES], df[CIBLE]


def decouper(X, y):
    """80 % / 20 %, toujours le meme decoupage (random_state fixe)."""

    return train_test_split(X, y, test_size=0.2, random_state=42)


def creer_preprocesseur(mots_du_nom=False):

    categories = ["fuel", "seller_type", "transmission", "owner"]

    if not mots_du_nom:
        categories = ["name"] + categories

    etapes = [
        ("cat", OneHotEncoder(handle_unknown="ignore"), categories),
        ("num", "passthrough", ["year", "km_driven"]),
    ]

    if mots_du_nom:
        # Une colonne 0/1 par mot present dans au moins 3 voitures
        etapes.append((
            "mots",
            CountVectorizer(binary=True, min_df=3, token_pattern=r"[^\s]+"),
            "name"
        ))

    return ColumnTransformer(transformers=etapes)


def creer_modele(algorithm, n_estimators, max_depth, max_features,
                 mots_du_nom, log_prix):
    """Construire la Pipeline complete (non entrainee) d'un essai."""

    regresseur = ALGORITHMES[algorithm](
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        random_state=42,
        n_jobs=2
    )

    if log_prix:
        # expm1 est applique automatiquement : predict() renvoie bien des INR
        regresseur = TransformedTargetRegressor(
            regressor=regresseur,
            func=np.log1p,
            inverse_func=np.expm1
        )

    return Pipeline(steps=[
        ("preprocessing", creer_preprocesseur(mots_du_nom)),
        ("model", regresseur)
    ])
