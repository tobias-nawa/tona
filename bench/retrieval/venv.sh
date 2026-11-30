#!/bin/sh
# Create the venv of the dense arms under work/ (research tool; not a dependency of Tona, not installed by any recipe).
# CPU wheels of torch; on a GPU machine install the matching torch build afterwards in the same venv.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
venv="$root/work/venv-retrieval"
python3 -m venv "$venv"
"$venv/bin/pip" install --quiet --upgrade pip
"$venv/bin/pip" install --quiet --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
"$venv/bin/pip" install --quiet numpy==2.5.5 transformers==5.24.1 sentence-transformers==6.3.0
"$venv/bin/pip" freeze > "$venv/freeze.txt"
echo "ready: $venv/bin/python bench/retrieval/evaluate.py --arms dense:qwen3-0.6b ..."
