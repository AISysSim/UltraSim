# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

# Two targets, each built from a checkout:
#   engine    the base install, from uv.lock with `uv sync --frozen` into /opt/ultrasim/.venv; runs
#             execution traces
#   full      the engine with Megatron and vLLM: docker/requirements-full.txt, the CUDA 13 builds of
#             docker/requirements-full-cu13.txt and UltraSim, installed by pip with `--no-deps` into the
#             NGC PyTorch container, which provides torch, Transformer Engine, flash-attn and apex
#             and NIXL, built from source against the UCX of that container
# docker build --target <target> -t ultrasim:<target> .
# docker run --gpus all --user "$(id -u):$(id -g)" -v ultrasim-cache:/cache ultrasim:<target> \
#     ultrasim simulate --input <experiment.yaml>
# A simulation needs the NVIDIA Container Toolkit: `--gpus` brings the host driver into the container.
# Any user runs an image: HOME and every cache are under /cache, which any user writes, as it does
# /opt/ultrasim/runs; a volume at /cache keeps the compiled kernel between containers. USER names
# the user for a library that asks, since `--user` gives an id with no passwd entry.
# `full` derives from the NGC PyTorch container and is never published.
# The image takes named paths of the tree and no baseline's source.

# Each base image is pinned by tag and by the digest of its multi-platform index.
ARG CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0
ARG NGC_PYTORCH_IMAGE=nvcr.io/nvidia/pytorch:26.01-py3@sha256:38ed2ecb2c16d10677006d73fb0a150855d6ec81db8fc66e800b5ae92741007e
# NIXL is pinned by tag and by the commit of the tag.
ARG NIXL_TAG=v1.0.1
ARG NIXL_COMMIT=d196ff6eee7217b5958cc7efcbbd5928599e252a

FROM ${UV_IMAGE} AS uv

FROM scratch AS source
COPY pyproject.toml uv.lock setup.py README.md LICENSE NOTICE /opt/ultrasim/
COPY ultrasim /opt/ultrasim/ultrasim
COPY data /opt/ultrasim/data
COPY examples /opt/ultrasim/examples
COPY tools /opt/ultrasim/tools
COPY docker/requirements-full.txt docker/requirements-full-cu13.txt /opt/ultrasim/

FROM ${CUDA_IMAGE} AS base
# g++ builds libmsk.so
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates g++ \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_PYTHON=3.12 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    VIRTUAL_ENV=/opt/ultrasim/.venv \
    PATH=/opt/ultrasim/.venv/bin:$PATH
WORKDIR /opt/ultrasim
COPY --from=source /opt/ultrasim/pyproject.toml /opt/ultrasim/uv.lock ./

# The uv cache lives in a build cache mount, so a rebuild reuses its downloads and no layer holds it.
FROM base AS engine
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project
COPY --from=source /opt/ultrasim/ ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen
# Last in its stage: an install step before it would leave a directory under /cache that only root writes.
RUN rm -rf /cache && mkdir -p /cache/home runs && chmod 1777 /cache /cache/home runs
ENV HOME=/cache/home \
    USER=ultrasim \
    ULTRASIM_CACHE_DIR=/cache/ultrasim
CMD ["bash"]

FROM ${NGC_PYTORCH_IMAGE} AS full
WORKDIR /opt/ultrasim
COPY --from=source /opt/ultrasim/ ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -r requirements-full.txt \
    && pip install --no-deps -r requirements-full-cu13.txt \
    && pip install --no-deps -e .
# NIXL, which vLLM's NixlConnector moves the KV cache with: `ultrasim calibrate --type cpu` runs it for
# an experiment with prefill and decode instances. It is built from source against the UCX of the
# container (HPC-X), which torch loads on import. The NIXL wheel of PyPI holds a UCX of its own, and
# with two UCX libraries in one process NIXL refuses GPU memory. The `nixl` package of PyPI is the
# import name that vLLM uses; the build's own name is `nixl_cu12` on every CUDA version.
ARG NIXL_TAG
ARG NIXL_COMMIT
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install meson==1.13.1 meson-python==0.22.1 patchelf==0.19.3.0 tomlkit==0.15.3 \
    && git clone --depth 1 --branch "${NIXL_TAG}" https://github.com/ai-dynamo/nixl /tmp/nixl \
    && test "$(git -C /tmp/nixl rev-parse HEAD)" = "${NIXL_COMMIT}" \
    && PKG_CONFIG_PATH=/opt/hpcx/ucx/lib/pkgconfig pip install --no-build-isolation --no-deps /tmp/nixl \
        -Csetup-args=-Ducx_path=/opt/hpcx/ucx -Csetup-args=-Denable_plugins=UCX \
        -Csetup-args=-Dbuild_tests=false -Csetup-args=-Dbuild_examples=false \
        -Csetup-args=-Ddisable_gds_backend=true \
    && pip install --no-deps "nixl==${NIXL_TAG#v}" \
    && rm -rf /tmp/nixl
# Last in its stage: an install step before it would leave a directory under /cache that only root writes.
RUN rm -rf /cache && mkdir -p /cache/home runs && chmod 1777 /cache /cache/home runs
ENV HOME=/cache/home \
    USER=ultrasim \
    ULTRASIM_CACHE_DIR=/cache/ultrasim
CMD ["bash"]
