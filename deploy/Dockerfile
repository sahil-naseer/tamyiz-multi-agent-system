# Production Dockerfile for Google Cloud Run — TAMYIZ Multi-Agent Intelligence Platform
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    TAMYIZ_ENV=production

WORKDIR /app

# Create non-root runtime user
RUN groupadd -r tamyiz && useradd -r -g tamyiz -d /app tamyiz

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY . /app
RUN mkdir -p /app/storage /app/outputs && chown -R tamyiz:tamyiz /app

USER tamyiz

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health')"

CMD ["uvicorn", "tamyiz.api.server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]

