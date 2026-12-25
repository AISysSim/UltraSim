#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

# Writes docker/requirements-full.txt from uv.lock, with hashes and without UltraSim itself: every extra's
# packages for the NGC PyTorch container, where the Dockerfile's `full` stage installs it with
# `--no-deps`. The container provides torch and torchvision built for its CUDA: the file holds
# neither, nor a package only they require (their CUDA libraries, triton), so the install keeps the
# container's. It also leaves out vLLM and the lock's CUDA 12 packages, which
# docker/requirements-full-cu13.txt, written by hand, replaces with their CUDA 13 builds, and nvidia-ml-py,
# which the container's pip constraint pins. CI runs this script and fails when the written file
# differs from the committed one.
# Usage: scripts/export_requirements.sh
set -eu
cd "$(dirname "$0")/.."

uv export --frozen --no-emit-project --no-default-groups --quiet --output-file docker/requirements-full.txt \
  --all-extras --prune torch --prune torchvision --prune torchaudio \
  --no-emit-package vllm --no-emit-package triton --no-emit-package cuda-bindings \
  --no-emit-package nvidia-cutlass-dsl-libs-cu12 --no-emit-package nvidia-cudnn-frontend \
  --no-emit-package torch-c-dlpack-ext --no-emit-package nvidia-ml-py
