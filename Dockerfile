# Not built or run on the development machine (Docker was not installed there). See README.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    SCOPED_TOOLS_WORK_DIR=/data SCOPED_TOOLS_UI_DIR=/app/ui

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

COPY ui ./ui
COPY bench ./bench

RUN useradd --create-home app && mkdir -p /data && chown -R app /data /app
USER app
VOLUME ["/data"]
EXPOSE 8000

# The API process starts the three MCP servers itself as stdio child processes.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
CMD ["uv", "run", "--no-sync", "uvicorn", "scoped_tools.api:app", "--host", "0.0.0.0", "--port", "8000"]
