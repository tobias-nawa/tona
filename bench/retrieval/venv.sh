#!/bin/sh
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Create the venv of the dense arms under work/ (a research tool; not a dependency of Tona, no recipe installs it).
# torch: with an NVIDIA GPU (nvidia-smi) the default PyPI build (CUDA libraries inside), otherwise the CPU wheel.
# TORCH_INDEX=<url> overrides. An existing venv with the pinned packages is left alone.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
venv="$root/work/venv-retrieval"
if "$venv/bin/python" -c "import sentence_transformers, transformers, torch" 2>/dev/null; then
    echo "venv ready: $venv"
    exit 0
fi
python3 -m venv "$venv"
if [ -n "${TORCH_INDEX:-}" ]; then
    "$venv/bin/pip" install --quiet --index-url "$TORCH_INDEX" torch==2.15.0
elif command -v nvidia-smi >/dev/null 2>&1; then
    "$venv/bin/pip" install --quiet torch==2.15.0
else
    "$venv/bin/pip" install --quiet --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
fi
"$venv/bin/pip" install --quiet numpy==2.5.5 transformers==5.24.1 sentence-transformers==6.3.0 pillow==11.3.0 torchvision==0.29.2
"$venv/bin/pip" freeze > "$venv/freeze.txt"
echo "venv ready: $venv"
