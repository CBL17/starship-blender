#!/bin/bash
# Run Blender in one of 3 slots so parallel agents never run more than 3 Blender jobs at once
# (RAM: a runaway job once crashed the machine). Each job is capped at 8 GB virtual memory.
# usage: scripts/blender_slot.sh -b file.blend --python script.py -- args
D=${BLENDER_SLOT_DIR:-/tmp/blender_slots_$(id -u)}; mkdir -p "$D"
for i in 1 2 3; do
  exec 9>"$D/$i.lock"
  if flock -n 9; then exec prlimit --as=8589934592 nice -n 10 blender "$@"; fi
done
exec 9>"$D/$(( (RANDOM % 3) + 1 )).lock"
flock 9 && exec prlimit --as=8589934592 nice -n 10 blender "$@"
