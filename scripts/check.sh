#!/bin/bash
# The checks CI runs. Run this before pushing.
#   scripts/check.sh           check formatting and lint
#   scripts/check.sh --fix     fix what can be fixed, then check
#   scripts/check.sh --build   also build the scene and website (needs `npm ci` in viewer/ and Blender 5.0.1)
set -euo pipefail
cd "$(dirname "$0")/.."
fix=0 build=0
for a in "$@"; do
  case $a in --fix) fix=1 ;; --build) build=1 ;; *) sed -n 2,5p "$0"; exit 2 ;; esac
done

want=$(sed -n 's/^ruff==//p' requirements-dev.txt)
if [ "$(ruff --version 2>/dev/null)" = "ruff $want" ]; then ruff=(ruff)
elif [ "$(python3 -m ruff --version 2>/dev/null)" = "ruff $want" ]; then ruff=(python3 -m ruff)
elif command -v uvx >/dev/null; then ruff=(uvx -q "ruff@$want")
else echo "Ruff $want is missing: pip install -r requirements-dev.txt" >&2; exit 1; fi

if [ $fix = 1 ]; then "${ruff[@]}" check -q --fix scripts || true; "${ruff[@]}" format -q scripts; fi
ok=1
"${ruff[@]}" format --check scripts || ok=0
"${ruff[@]}" check scripts || ok=0
[ $ok = 1 ] || { echo "FAILED: run scripts/check.sh --fix, then fix what is left by hand." >&2; exit 1; }

if [ $build = 1 ]; then
  if python3 -c 'import bpy' 2>/dev/null; then python3 scripts/build_site.py
  else blender -b --factory-startup --python-exit-code 1 --python scripts/build_site.py; fi
fi
echo "All checks passed."
