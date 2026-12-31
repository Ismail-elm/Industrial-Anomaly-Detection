# Une seule image pour l'API et la démo : docker-compose.yml choisit la commande à lancer
FROM python:3.10-slim

WORKDIR /app

# Les bibliothèques d'abord : cette étape longue est gardée en cache tant qu'elles ne changent pas
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY api.py app.py ./
COPY examples ./examples

# Arrête la construction tout de suite s'il manque une bibliothèque
RUN python -c "import api, streamlit"

# Ne pas tourner en administrateur
RUN useradd --create-home appuser
USER appuser

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
