FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models DATA_DIR=/data \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
WORKDIR /app

# Tesseract powers the scanned-PDF OCR fallback
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image small enough for 2 GB hosts
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the small retrieval models into the image
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2'); from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M; m='cross-encoder/ms-marco-MiniLM-L-6-v2'; T.from_pretrained(m); M.from_pretrained(m)"
COPY src ./src
COPY app.py .
COPY sample_docs ./sample_docs
RUN mkdir -p /data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health')"
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
