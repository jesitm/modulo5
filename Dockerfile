# Imagen de la API de scoring de créditos (v1.3.0)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/salidas \
    PORT=8000

WORKDIR /app

# 1) Dependencias (capa separada: solo se reconstruye si cambia requirements-api.txt)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2) Código de la API y modelo entrenado (ver .dockerignore para lo que se excluye)
COPY src/model_deploy.py src/ft_engineering.py src/cargar_datos.py ./src/
COPY salidas/ ./salidas/

# 3) Usuario sin privilegios
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "model_deploy:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
