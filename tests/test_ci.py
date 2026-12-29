"""Tests automatiques de l'API, sans serveur (lances par la CI).

Prerequis : python ci/entrainer_ci.py (cree api/model).
"""

import os

from pathlib import Path

import pytest

# app.py lit MODEL_URI a l'import : il faut le definir avant
os.environ["MODEL_URI"] = str(
    Path(__file__).resolve().parent.parent / "api" / "model"
)

from fastapi.testclient import TestClient

from api.app import app


client = TestClient(app)

VOITURE = {
    "name": "Hyundai Verna",
    "year": 2018,
    "km_driven": 65000,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner"
}


def prix(**changements):
    reponse = client.post("/predict", json={**VOITURE, **changements})
    assert reponse.status_code == 200
    return reponse.json()["predicted_price"]


def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


def test_prediction_valide():
    reponse = client.post("/predict", json=VOITURE)
    assert reponse.status_code == 200
    assert reponse.json()["currency"] == "INR"
    # bornes du jeu de donnees
    assert 20_000 <= reponse.json()["predicted_price"] <= 8_900_000


def test_voiture_recente_plus_chere():
    assert prix(year=2018) > prix(year=2008)


def test_marque_prise_en_compte():
    assert prix(name="BMW X5") > prix(name="Maruti Alto")


def test_nom_inconnu_accepte():
    assert prix(name="Marque Jamais Vue") > 0


@pytest.mark.parametrize("changement", [
    {"year": "abc"},
    {"year": 1800},
    {"km_driven": -5},
    {"fuel": "Eau"},
    {"name": ""},
])
def test_donnee_invalide_refusee(changement):
    reponse = client.post("/predict", json={**VOITURE, **changement})
    assert reponse.status_code == 422


def test_champ_manquant_refuse():
    incomplete = {k: v for k, v in VOITURE.items() if k != "year"}
    assert client.post("/predict", json=incomplete).status_code == 422
