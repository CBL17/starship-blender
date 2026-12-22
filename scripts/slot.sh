#!/bin/bash
# Run a heavy command in one of 3 slots, so parallel agents never run more than 3 Blender jobs at once.
# On Linux each job is also capped at 8 GB of memory (a runaway job once crashed the machine).
# --data counts what a job allocates. --as would count reserved addresses too, and node reserves 40 GB for 1 GB of use.
# usage: scripts/slot.sh uv run --no-sync python scripts/build_site.py
command -v flock >/dev/null && command -v prlimit >/dev/null || exec "$@"
D=${BLENDER_SLOT_DIR:-/tmp/blender_slots_$(id -u)}; mkdir -p "$D"
for i in 1 2 3; do
  exec 9>"$D/$i.lock"
  if flock -n 9; then exec prlimit --data=8589934592 nice -n 10 "$@"; fi
done
exec 9>"$D/$(( (RANDOM % 3) + 1 )).lock"
flock 9 && exec prlimit --data=8589934592 nice -n 10 "$@"
