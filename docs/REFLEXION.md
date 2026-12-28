# Réflexion sur les essais SmartCar

## Comparaison des modèles

| Essai | Arbres | Profondeur | MAE |
|---|---:|---:|---:|
| 1 | 50 | 5 | 178185.76 |
| 2 | 100 | 10 | 167047.78 |
| 3 | 200 | None | 156462.56 |

## Meilleur modèle

L'essai 3 possède le MAE de validation le plus faible.

## Limites actuelles

- Absence de suivi automatique des expériences.
- Un seul modèle sauvegardé dans model.pkl.
- Difficulté à retrouver les anciens modèles.
- Performances limitées sur certaines voitures coûteuses.

## Solutions MLOps

Git permettra de versionner le code.

MLflow permettra de conserver les paramètres,
les métriques et les modèles de chaque essai.

## TP3 : MLflow Tracking

### 1. Quel est le meilleur modele ? Peut-on le prouver ?

Le meilleur modele est l'essai-3.

Hyperparametres :
- n_estimators : 200
- max_depth : None
- random_state : 42

Metriques de validation :
- MAE : 156462.56 INR
- RMSE : 447001.99 INR
- R2 : 0.348766

MLflow conserve les resultats de chaque experience.
Le script lire_runs.py permet de selectionner
automatiquement le meilleur modele selon le MAE.

### 2. Peut-on retrouver exactement un ancien modele ?

Oui, MLflow conserve les modeles de chaque run.

La fonction mlflow.sklearn.load_model()
permet de recharger un modele sauvegarde
sans refaire son entrainement.

Notre modele recharge a predit un prix
de 734929.99 INR pour une nouvelle voiture.

### 3. Un collegue peut-il reproduire notre travail ?

En partie, oui.

Git conserve le code source et son historique.
MLflow conserve les parametres, les metriques
et les modeles entraines.

Le fichier requirements-tp3.txt contient
les versions des bibliotheques utilisees.

Cependant, les differences entre les environnements
peuvent influencer les resultats.

Docker permettra de reduire ce probleme au TP5.
## TP4 : Model Registry et API FastAPI

### 1. Comment designer officiellement le modele a utiliser ?

Nous avons enregistre notre meilleur modele dans
le Model Registry sous le nom smartcar-model.

L'alias champion designe la version selectionnee.

Son adresse est :

models:/smartcar-model@champion

Notre champion est la version 1, issue de l'essai 3.

### 2. Comment une application peut-elle utiliser le modele ?

Nous avons cree une API avec FastAPI.

Elle expose deux routes :

- GET /health : verifier la disponibilite de l'API.
- POST /predict : predire le prix d'une voiture.

Une application envoie les caracteristiques
de la voiture au format JSON et recoit
le prix estime en INR.

Pydantic verifie les donnees avant la prediction.

Nos tests ont retourne les codes HTTP 200
pour les requetes valides et 422 pour
les donnees invalides.

### 3. Que se passe-t-il quand on change de champion ?

On peut deplacer l'alias champion vers une
autre version du modele dans le Registry.

Nous avons teste le passage de la version 1
vers la version 2, puis le retour a la version 1.

Il suffit de redemarrer l'API pour charger
le nouveau champion.

Le code de l'API et celui des applications
clientes restent inchanges.
## Amelioration du modele : essais 4 et 5

### Pourquoi les essais 1 a 3 plafonnent a R2 = 0.35 ?

La colonne name contient 1491 noms differents.
Avec OneHotEncoder, chaque nom devient une categorie isolee :
un nom absent de l'entrainement n'apporte aucune information,
meme si la marque est connue.

### Qu'est-ce qui a change ?

- Le nom est decoupe en mots avec CountVectorizer :
  « Maruti Swift VDI » donne maruti, swift, vdi.
  Le modele reconnait donc la marque d'une voiture jamais vue.
- Le modele apprend log(prix), car quelques voitures
  sont beaucoup plus cheres que les autres.
- L'essai 5 remplace Random Forest par Extra Trees.

| Essai | MAE validation | R2 validation |
|---|---:|---:|
| 3 | 156462.56 | 0.349 |
| 4 | 118556.32 | 0.480 |
| 5 | 114671.64 | 0.506 |

Le nouveau champion est l'essai 5.
Sur le test : MAE 110783 INR et R2 0.683
(essai 3 : MAE 150061 INR et R2 0.513).

### Limites

- Les erreurs restent fortes sur les voitures de luxe, trop rares.
- Le R2 varie beaucoup selon le decoupage (0.51 en validation,
  0.68 en test) : quelques voitures tres cheres suffisent a le changer.
- Les donnees s'arretent en 2020 et concernent le marche indien.
