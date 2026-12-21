# One image serves the API and the built React UI (api/main.py mounts web/dist at /).

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY api/ api/
COPY src/ src/
COPY scripts/ scripts/
COPY --from=web /web/dist web/dist

# Non-root: the agent's sandbox runs as a subprocess of this user, so it inherits no privileges.
RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/api/processes', timeout=4)"
# Run from /tmp: DuckDB spills to ./.tmp, and compose mounts the rest of the filesystem read-only.
WORKDIR /tmp
CMD ["python", "-m", "uvicorn", "--app-dir", "/app", "--factory", "api.main:create_app", "--host", "0.0.0.0", "--port", "8001"]
