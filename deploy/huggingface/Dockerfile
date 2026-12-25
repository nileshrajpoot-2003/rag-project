# Single-container build for Hugging Face Spaces (public demo).
# Local Qdrant storage + local BGE embeddings; the chat model is reached via
# the OPENROUTER_API_KEY Space secret.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_DEMO_MODE=true \
    RAG_REQUIRE_AUTH=false \
    LANGSMITH_TRACING=false \
    RAG_DATABASE_PATH=/app/data/chatbot.db \
    RAG_QDRANT_PATH=/app/data/qdrant_storage \
    FASTEMBED_CACHE_PATH=/app/fastembed_cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so the first request is fast.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY . .

# Hugging Face runs containers as uid 1000.
RUN useradd --create-home --uid 1000 user \
    && mkdir -p /app/data \
    && chown -R user:user /app/data /app/fastembed_cache
USER user

EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "streamlit_rag_frontend.py", \
     "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true", \
     "--server.maxUploadSize=10", "--browser.gatherUsageStats=false", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
