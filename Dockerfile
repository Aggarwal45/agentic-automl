# Agentic AutoML (Phase 11): ONE image for the api, the worker and the ui.
# docker-compose.yml starts it three times. API keys are never in the image: Compose
# passes .env when the containers start (.dockerignore keeps .env out of the build).
FROM python:3.12-slim

# LightGBM needs the OpenMP library (libgomp1) on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# uv, the same version as in development. It installs exactly what uv.lock says.
COPY --from=ghcr.io/astral-sh/uv:0.10.11 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1. The packages only. This layer is reused while only our own code changes.
#    --locked: stop if uv.lock does not match pyproject.toml. --no-dev: no pytest, no ruff.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Our code, then the project itself. AutoGluon is not installed: it has its own
#    environment for the benchmark only.
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
COPY demo_runs ./demo_runs
COPY benchmarks ./benchmarks
COPY evals ./evals
COPY examples ./examples
RUN uv sync --locked --no-dev

# Run as a normal user, not root. Runs, uploads and the database go to /app/artifacts,
# which docker-compose.yml mounts as a volume.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/artifacts \
    && chown app:app /app/artifacts
USER app

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address", "0.0.0.0", \
     "--server.port", "8501", "--browser.gatherUsageStats", "false", \
     "--client.toolbarMode", "minimal"]
