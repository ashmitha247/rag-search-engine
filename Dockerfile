FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY cli ./cli
COPY README.md ./
RUN uv sync --frozen --no-dev

ENTRYPOINT ["uv", "run"]
CMD ["cli/keyword_search_cli.py"]
