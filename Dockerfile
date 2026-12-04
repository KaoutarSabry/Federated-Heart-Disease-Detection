FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DEFAULT_TIMEOUT=120

# Couche 1 : torch seul (version CPU), mise en cache dès qu'elle réussit
RUN pip install --no-cache-dir --retries 10 \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0

# Couche 2 : le reste des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 10 -r requirements.txt

COPY . .

EXPOSE 8080 8501
CMD ["python", "-m", "server.server"]