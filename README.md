# SmartCar MLOps

[![CI SmartCar](https://github.com/emna-mkhinini/smartcar-mlops/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/emna-mkhinini/smartcar-mlops/actions/workflows/ci.yml)

Prédire le prix de vente d'une voiture d'occasion à partir de ses
caractéristiques, avec une chaîne MLOps complète : du modèle au déploiement.

- Module : MLOps, École Polytechnique de Sousse, 2026-2027
- Enseignant : Bilel Amdouni
- Binôme : Emna Mkhinini et Ines Hmila

## La chaîne

```mermaid
flowchart LR
    A[data/<br/>CSV] --> B[training/<br/>5 essais]
    B --> C[MLflow<br/>runs]
    C --> D[Registry<br/>alias champion]
    D --> E[api/<br/>FastAPI]
    E --> F[docker/<br/>image]
    F --> G[CI/CD<br/>GitHub Actions + Jenkins]
    G --> H[GHCR]
    H --> I[k8s/<br/>2 réplicas]
```

## Démarrer en une commande

Prérequis : Docker Desktop démarré, ports 5000 et 8000 libres.

```powershell
docker compose -f docker/docker-compose.yml up -d --build
```

1. `mlflow` démarre (tracking et Registry) ;
2. `entrainement` entraîne le modèle, l'enregistre avec l'alias `champion`,
   puis s'arrête (il ne refait rien si un champion existe déjà) ;
3. `api` charge le champion et répond.

| Service | Adresse |
|---|---|
| API (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

Arrêter : `docker compose -f docker/docker-compose.yml down`
(ajouter `-v` efface aussi les runs et le Registry).

## L'API

| Route | Rôle |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `POST /predict` | prix estimé en INR ; 422 si une donnée est invalide |

```json
{
  "name": "Hyundai Verna",
  "year": 2018,
  "km_driven": 65000,
  "fuel": "Diesel",
  "seller_type": "Individual",
  "transmission": "Manual",
  "owner": "First Owner"
}
```

## Données

[Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
(Kaggle) : 4340 annonces, 3577 après suppression des doublons, 7 variables,
cible `selling_price` en roupies indiennes (INR). Détails : [data/README.md](data/README.md).

## Modèle et résultats

Découpage : 80 % entraînement / 20 % test, puis 20 % de l'entraînement pour la
validation. Les essais sont comparés sur la **validation** ; le test ne sert
qu'à l'évaluation finale.

| Essai | Modèle | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| 1 | Random Forest, 50 arbres, profondeur 5 | 178 186 | 447 052 | 0.349 |
| 2 | Random Forest, 100 arbres, profondeur 10 | 167 048 | 447 523 | 0.347 |
| 3 | Random Forest, 200 arbres | 156 463 | 447 002 | 0.349 |
| 4 | Random Forest, mots du nom, log(prix) | 118 556 | 399 241 | 0.480 |
| **5** | **Extra Trees, mots du nom, log(prix)** | **114 672** | **389 158** | **0.506** |

Essai 5 sur le **test** : MAE 110 783 INR, RMSE 319 550 INR, R² 0.683.

La MAE est la métrique de choix : c'est l'erreur moyenne en roupies, et elle
est moins sensible que la RMSE aux quelques voitures de luxe.
Explications : [docs/REFLEXION.md](docs/REFLEXION.md).

## Installation locale

Python 3.12, depuis la racine du projet :

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
```

| Étape | Commande |
|---|---|
| Lancer les essais | `python training/train_mlflow.py` |
| Comparer les runs | `python training/lire_runs.py` |
| Évaluer sur le test | `python training/train_final.py` |
| Enregistrer le champion | `python registry/register_model.py` |
| Voir MLflow | `mlflow ui` |
| Lancer l'API | `uvicorn app:app --app-dir api --port 8000` |
| Tests automatiques | `python ci/entrainer_ci.py` puis `pytest -v` |

Image seule, avec le modèle à l'intérieur :

```powershell
python ci/entrainer_ci.py
docker build -f docker/Dockerfile -t smartcar-api:1.0 .
docker run --rm -p 8000:8000 smartcar-api:1.0
```

## CI/CD

À chaque push sur `develop` ou `projet-*`, GitHub Actions
([ci.yml](.github/workflows/ci.yml)) et Jenkins ([Jenkinsfile](Jenkinsfile))
enchaînent : installation, entraînement (refusé si MAE > 130 000 ou R² < 0.60),
tests pytest, construction de l'image, test de l'API dans le conteneur.
Depuis `develop` seulement, l'image est publiée :

```powershell
docker pull ghcr.io/emna-mkhinini/smartcar-api:latest
```

Jenkins : `docker compose -f jenkins/docker-compose.yml up -d --build`, puis
http://localhost:8080. Créer l'identifiant `github-pat`, un job *Multibranch
Pipeline* (branches `develop projet-*`), et un webhook GitHub vers
`https://<adresse-ngrok>/github-webhook/`.

## Kubernetes (bonus)

```powershell
minikube start
minikube image load smartcar-api:1.0
kubectl create namespace smartcar
kubectl apply -f k8s/
kubectl rollout status deployment/smartcar-api -n smartcar
minikube service smartcar-api -n smartcar --url
```

Mise à jour sans coupure (2 Pods prêts en permanence), puis retour arrière :

```powershell
docker build -f docker/Dockerfile -t smartcar-api:1.1 .
minikube image load smartcar-api:1.1
kubectl set image deployment/smartcar-api api=smartcar-api:1.1 -n smartcar
kubectl rollout undo deployment/smartcar-api -n smartcar
```

## Arborescence

```text
data/        jeu de données
notebooks/   exploration et premiers essais
training/    modele.py (essais), entraînement suivi par MLflow
registry/    enregistrement, alias champion, export du modèle
api/         API FastAPI (api/model est généré, hors Git)
tests/       test_ci.py (pytest), test_api.py (API déjà lancée)
ci/          entraînement et test de l'image dans la CI
docker/      Dockerfile et docker-compose.yml
jenkins/     serveur Jenkins
k8s/         ConfigMap, Deployment, Service
docs/        réflexion sur les essais
```

Jamais dans Git : `venv/`, `mlruns/`, `mlflow.db`, `api/model/`, et tout jeton
ou mot de passe.
