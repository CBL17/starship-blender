#!/bin/bash
# Run once per clone. Installs Python 3.11, Blender (the bpy package), Ruff and the viewer's packages, and turns on the pre-push check.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
command -v npm >/dev/null || { echo "Install Node.js first (needed for the viewer): https://nodejs.org" >&2; exit 1; }
uv sync --locked
(cd viewer && npm ci --ignore-scripts --no-fund --no-audit)
git config core.hooksPath .githooks
uv run --no-sync python -c 'import bpy; print("Ready: Blender", bpy.app.version_string, "as a Python package")'
