# Image de base Python 3.11 slim
FROM python:3.11-slim

# Répertoire de travail
WORKDIR /app

# Copier requirements.txt en premier (cache Docker)
COPY requirements.txt .

# Installer les dépendances
# gcc : psutil 5.9.x (dépendance d'evidently) n'a pas de wheel Linux arm64 (Mac Apple Silicon),
# il faut donc le compiler ; le compilateur est retiré ensuite pour garder l'image légère
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev >/dev/null \
 && pip install --no-cache-dir -r requirements.txt \
 && apt-get purge -y -qq gcc libc6-dev >/dev/null && apt-get autoremove -y -qq >/dev/null \
 && rm -rf /var/lib/apt/lists/*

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
