# syntax=docker/dockerfile:1
FROM python:3.13.18-slim-bookworm

# system libraries for opencv; procps provides `ps` for nf-core/spatialxe
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 procps \
    && rm -rf /var/lib/apt/lists/*

# CuPy cache in /tmp: nf-core/spatialxe runs without a writable home
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    CUPY_CACHE_DIR=/tmp/cupy_cache \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# install segger; uv reads the package indexes from pyproject.toml in /src
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.9,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv venv "$VIRTUAL_ENV" && uv pip install .

RUN useradd --create-home segger
USER segger
WORKDIR /data

# no entrypoint, so commands run as `docker run <image> segger segment ...`
CMD ["segger", "--help"]
