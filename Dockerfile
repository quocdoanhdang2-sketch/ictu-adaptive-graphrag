FROM python:3.11-slim

WORKDIR /app

# Install uv for fast deterministic dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev || uv sync --no-dev

COPY configs ./configs
COPY src ./src

EXPOSE 8000 8501
