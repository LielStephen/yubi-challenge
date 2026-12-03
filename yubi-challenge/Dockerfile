#Pin the base image by its immutable SHA-256 digest because mutable tags (like :3.11-slim)
#silently change when upstream OS/security layers rebuild; digest pinning ensures reproducible builds.
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

#Copy pyproject.toml first so dependency layers stay cached when only src/ or tests/ change.
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    setuptools==80.9.0 \
    wheel==0.45.1 \
    fastapi==0.135.3 \
    numpy==2.3.5 \
    pydantic==2.13.5 \
    scipy==1.17.1 \
    typer==0.24.1 \
    tzdata==2025.2 \
    uvicorn==0.38.0

COPY src ./src
COPY data ./data
COPY README.md SUBMISSION.md Makefile ./

RUN pip install --no-cache-dir . && \
    groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid appuser --shell /sbin/nologin --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

ENTRYPOINT ["python", "-m", "bond_engine.cli", "price", "--input", "data/sample/bonds.csv", "--curve", "data/sample/curve.csv", "--settlement-date", "2026-06-15"]
