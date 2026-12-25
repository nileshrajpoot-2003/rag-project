FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_REQUIRE_AUTH=true \
    RAG_DATABASE_PATH=/app/data/chatbot.db \
    RAG_QDRANT_PATH=/app/data/qdrant_storage \
    FASTEMBED_CACHE_PATH=/app/data/fastembed_cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /app/.streamlit \
    && chown -R appuser:appuser /app/data /app/.streamlit

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"

CMD ["python", "-m", "streamlit", "run", "streamlit_rag_frontend.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
