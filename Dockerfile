# 1. Image de base légère (même version de Python que le venv)
FROM python:3.12-slim

# 2. Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Dossier de travail dans le conteneur
WORKDIR /app

# 4. Copier d'abord requirements.txt (optimise le cache Docker)
COPY requirements.txt .

# 5. Installer les dépendances (cache pip + timeout long pour réseau lent)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries 10 -r requirements.txt

# 6. Copier le reste du projet
COPY . .

# 7. Port exposé par l'API
EXPOSE 8000

# 8. Lancer FastAPI avec uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
