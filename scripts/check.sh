#!/bin/bash
# The checks CI runs. Run this before pushing (after scripts/setup.sh, once per clone).
#   scripts/check.sh           check formatting and lint
#   scripts/check.sh --fix     fix what can be fixed, then check
#   scripts/check.sh --build   also test the running in the viewer, and build the scene and website
set -euo pipefail
cd "$(dirname "$0")/.."
fix=0 build=0
for a in "$@"; do
  case $a in --fix) fix=1 ;; --build) build=1 ;; *) sed -n 2,5p "$0"; exit 2 ;; esac
done
command -v uv >/dev/null || { echo "uv is missing: see scripts/setup.sh" >&2; exit 1; }
ruff() { uv run -q --locked --only-group dev ruff "$@"; }   # does not download Blender

if [ $fix = 1 ]; then ruff check -q --fix scripts || true; ruff format -q scripts; fi
ok=1
ruff format --check scripts || ok=0
ruff check scripts || ok=0
[ $ok = 1 ] || { echo "FAILED: run scripts/check.sh --fix, then fix what is left by hand." >&2; exit 1; }
if [ $build = 1 ]; then
  node --test viewer/run.test.mjs
  scripts/slot.sh uv run --no-sync python scripts/build_site.py
fi
echo "All checks passed."
