"""Demarrer l'image Docker et verifier que l'API repond DANS le conteneur.

Usage : python ci/tester_image.py smartcar-api:1.0

Les requetes partent du conteneur lui-meme (docker exec) : le test marche
donc aussi depuis Jenkins, qui tourne lui-meme dans un conteneur.
"""

import subprocess
import sys
import time


APPEL = """
import json, urllib.request
base = "http://127.0.0.1:8000"
print(urllib.request.urlopen(base + "/health", timeout=5).read().decode())
voiture = {"name": "Hyundai Verna", "year": 2018, "km_driven": 65000,
           "fuel": "Diesel", "seller_type": "Individual",
           "transmission": "Manual", "owner": "First Owner"}
requete = urllib.request.Request(
    base + "/predict", json.dumps(voiture).encode(),
    {"Content-Type": "application/json"})
reponse = json.load(urllib.request.urlopen(requete, timeout=20))
print(reponse)
assert reponse["predicted_price"] > 0
"""


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


demarrage = docker("run", "-d", sys.argv[1])

if demarrage.returncode != 0:
    sys.exit(demarrage.stderr)

conteneur = demarrage.stdout.strip()

try:
    for _ in range(30):
        essai = docker("exec", conteneur, "python", "-c", APPEL)

        if essai.returncode == 0:
            print(essai.stdout)
            print("Image valide")
            break

        time.sleep(2)
    else:
        journal = docker("logs", conteneur)
        sys.exit(essai.stderr + journal.stdout + journal.stderr)
finally:
    docker("rm", "-f", conteneur)
