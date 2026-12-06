# Hyundai Automotive Assistant: container image (works on Hugging Face Spaces, Render, Railway, any Docker host)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOME=/home/user PORT=7860 COOKIE_SECURE=true \
    EMBED_BATCH=8 EMBED_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 INGEST_WORKERS=1
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the embedding model at build time so the first start is fast.
COPY app/config.py app/__init__.py ./app/
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/.models')"

COPY . .
RUN mkdir -p /app/data && chown -R user:user /app
USER user

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
