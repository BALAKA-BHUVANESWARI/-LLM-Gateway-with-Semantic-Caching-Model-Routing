FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
# CPU-only torch keeps the image small (no GPU needed for MiniLM); the rest comes from PyPI.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu  && pip install --no-cache-dir -r requirements.txt
# Run as an unprivileged user: a flaw in the gateway or a library then cannot rewrite the image or touch root-owned files.
# /srv/data/audit is where the audit log goes (a volume in docker-compose.yml); the application code stays read-only.
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin gateway  && mkdir -p /opt/hf /srv/data/audit && chown -R gateway:gateway /opt/hf /srv/data
USER gateway
# Bake the embedding model into the image so startup needs no download.
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
COPY app ./app
COPY config ./config
COPY router ./router
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
# app.serve is uvicorn plus what several workers need; WEB_CONCURRENCY sets how many (default 1, README "Several workers").
CMD ["python", "-m", "app.serve", "--host", "0.0.0.0", "--port", "8000"]
