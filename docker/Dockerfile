# Construire depuis la RACINE du projet :
#   docker build -f docker/Dockerfile -t smartcar-api:1.0 .

# 1. Meme version de Python que celle de l'entrainement
FROM python:3.12-slim

WORKDIR /app

# 2. Bibliotheques d'abord : cette couche reste en cache tant que
#    requirements.txt ne change pas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. Code de l'API, et modele s'il a ete exporte dans api/model
COPY api/ ./

# 4. Par defaut, charger le modele copie dans l'image
ENV MODEL_URI=model

EXPOSE 8000

# 0.0.0.0 : joignable depuis l'exterieur du conteneur
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
