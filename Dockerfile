FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8765 \
    SCALPING_DATA_DIR=/app/data \
    SCALPING_MODELS_DIR=/app/models \
    SCALPING_REPORTS_DIR=/app/reports \
    SCALPING_JOURNAL_DB=/app/data/trading_journal.db

# libgomp1 is required by LightGBM on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src

RUN pip install --upgrade pip && pip install .

RUN mkdir -p /app/data /app/models /app/reports

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${PORT:-8765}/health" || exit 1'

# Respect dynamic $PORT injected by Render / Railway / Fly.io
CMD ["sh", "-c", "scalping-ai serve --host 0.0.0.0 --port ${PORT:-8765}"]
