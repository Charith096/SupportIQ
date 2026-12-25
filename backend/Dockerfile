FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
COPY backend/requirements-ai.txt ./requirements-ai.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optional: uncomment to bake ChromaDB, SentenceTransformers, and Gemini SDK into image
# RUN pip install -r requirements-ai.txt

COPY backend/ ./
COPY sample_data/ /app/sample_data/
COPY evaluation/ /app/evaluation/

RUN mkdir -p /app/data/uploads /app/data/chroma

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
