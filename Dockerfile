FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GLOG_minloglevel=2 \
    TF_CPP_MIN_LOG_LEVEL=3

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgles2 \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-render.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-render.txt

COPY data/processed/extraction_summary.json ./data/processed/extraction_summary.json
COPY ml_pipeline ./ml_pipeline
COPY mobile_app ./mobile_app

CMD ["sh", "-c", "uvicorn mobile_app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
