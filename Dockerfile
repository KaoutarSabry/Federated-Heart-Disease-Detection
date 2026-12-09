
# Base Python
FROM python:3.12-slim

# Configuration Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# Repertoire de travail
WORKDIR /app

# Dependances systeme
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Copier les dependances verrouillees
COPY requirements-lock-docker.txt .

# Installer PyTorch CPU depuis son index officiel uniquement
RUN python -m pip install \
    --timeout=120 \
    --retries=10 \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0+cpu

# Installer les autres dependances depuis PyPI
RUN grep -v '^torch==' requirements-lock-docker.txt \
    > requirements-lock-app.txt && \
    python -m pip install \
    --timeout=120 \
    --retries=10 \
    --index-url https://pypi.org/simple \
    -r requirements-lock-app.txt

# Verification des dependances
RUN python -m pip check

# Copier le projet
COPY . .

# Ports Streamlit et Flower
EXPOSE 8501 8080

# Demarrage de Streamlit
CMD ["python", "-m", "streamlit", "run", "interface/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
