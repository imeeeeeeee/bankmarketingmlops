# Image de base Python 3.11 slim
FROM python:3.11-slim

# Répertoire de travail
WORKDIR /app

# Copier requirements.txt en premier (cache Docker)
COPY requirements.txt .

# Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Copier le reste du code (+ modèle exporté et données de référence, cf. .dockerignore)
COPY . .

# Exposer le port de l'API
EXPOSE 8000

# Variable d'environnement MLflow (mlruns monté avec -v $(pwd)/mlruns:/app/mlruns)
ENV MLFLOW_TRACKING_URI=file:///app/mlruns
ENV PYTHONUNBUFFERED=1

# Healthcheck : utilisé par Docker / Kubernetes / load balancers
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Commande de démarrage uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
