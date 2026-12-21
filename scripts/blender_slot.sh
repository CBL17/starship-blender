#!/bin/bash
# slot.sh for the full Blender app, if you have it: scripts/blender_slot.sh -b file.blend --python script.py -- args
exec "$(dirname "$0")/slot.sh" blender "$@"
