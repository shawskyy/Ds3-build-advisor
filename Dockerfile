# Serving image: FastAPI by default, the Streamlit demo with another command.
#   docker build -t ds3-build-advisor .
#   docker run -p 8000:8000 ds3-build-advisor                       # API on :8000/docs
#   docker run -p 8501:8501 ds3-build-advisor streamlit run app/streamlit_app.py \
#       --server.port 8501 --server.address 0.0.0.0                 # demo on :8501
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    DS3_ARTIFACTS_DIR=/app/artifacts \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# 1. Dependencies only: this layer is cached until pyproject.toml / uv.lock change.
#    --no-default-groups: runtime dependencies only (no PyTorch, no training tools).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project

# 2. The code and the trained artifacts.
COPY src ./src
COPY app ./app
COPY artifacts ./artifacts
RUN uv sync --frozen --no-default-groups

# Do not run as root inside the container.
RUN useradd --create-home advisor
USER advisor

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "ds3_build_advisor.api:app", "--host", "0.0.0.0", "--port", "8000"]
