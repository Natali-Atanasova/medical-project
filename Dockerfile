FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MEDICAL_DB=/data/app.db \
    MEDICAL_STORAGE=/data/storage

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY ocr_pipeline.py fields.py classify.py analyze.py ./

RUN mkdir -p /data/storage

EXPOSE 8765

# Demo DB is ephemeral; seed gives demo users + demo patient. Do NOT put real patient data here.
CMD ["sh", "-c", "python -m app.seed && python -m app.server --host 0.0.0.0 --port ${PORT:-8765}"]
