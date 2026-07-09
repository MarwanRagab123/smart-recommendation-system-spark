# ═══════════════════════════════════════════════════════════════
# CineAI — Production Dockerfile
#
# Build:  docker build -t cineai .
# Run:    docker run -p 5000:5000 \
#           -v ./data:/app/data \
#           -v ./models:/app/models \
#           cineai
# ═══════════════════════════════════════════════════════════════

FROM python:3.11-slim

# ── System deps: Java is required by Apache Spark ─────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-21-jre-headless \
        procps \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# ── Workdir ───────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies (layer cached unless pyproject changes) ─
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
        pyspark==3.5.1 \
        numpy>=1.24.0 \
        flask>=3.0.3 \
        gunicorn>=21.2.0 \
        pyyaml>=6.0.1

# ── Application code ──────────────────────────────────────────
COPY config.yaml ./
COPY src/ ./src/

# ── Runtime directories (data + models come via volume mounts) ─
RUN mkdir -p data models

# ── Python path so `import spark_session` etc. work ───────────
ENV PYTHONPATH=/app/src

# ── Spark tuning ──────────────────────────────────────────────
ENV PYSPARK_PYTHON=python3
ENV SPARK_LOCAL_IP=127.0.0.1

# ── Expose Flask port ─────────────────────────────────────────
EXPOSE 5000

# ── Gunicorn: single worker (PySpark + JVM is single-process) ─
#   --timeout 300   : allow long Spark init time on first request
#   --preload       : initialise Spark before forking (safe w/ 1 worker)
CMD ["gunicorn", \
     "--workers", "1", \
     "--bind", "0.0.0.0:5000", \
     "--timeout", "300", \
     "--preload", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "src.app:app"]
