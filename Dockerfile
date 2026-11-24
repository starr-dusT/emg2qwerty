# Python 3.10 env for emg2qwerty. The project directory is mounted at /workspace
# at runtime (see justfile), so code edits don't need a rebuild. PyPI torch
# wheels bundle CUDA; the GPU driver is injected via CDI (--device nvidia.com/gpu=all).
FROM python:3.10.13-slim-bookworm

# Toolchain + libs for building kenlm and python-levenshtein from source
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git \
        libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev \
        libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt

ENV PYTHONPATH=/workspace
WORKDIR /workspace
