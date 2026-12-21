#!/bin/bash
# build the W3 scene and render clay checks (two Blender jobs in parallel). round3.sh ["extra clay views"]
cd "$(dirname "$0")/.."; O=work/scene_w3.blend
scripts/blender_slot.sh -b --factory-startup --python scripts/build3.py -- $O 2>&1 | grep -E "BUILT|Error|line|SAVED"
(scripts/blender_slot.sh -b $O --python scripts/clay.py -- work/w3/clay f1:frame=1 f300:frame=300 f700:frame=700 2>&1 | grep -iE "error|line")&
(scripts/blender_slot.sh -b $O --python scripts/clay.py -- work/w3/clay ${1:-farm:20,20,60,40,120,0,50 rack:95,85,45,128,132,2,45 left:-30,60,45,-70,125,2,45 all:-330,-190,190,10,50,10,45} 2>&1 | grep -iE "error|line")& wait
[ -f reference/b23_static_fire.mp4 ] || { echo "no reference video: skipped the comparisons"; exit 0; }
for f in 1 300 700; do "${PY:-work/venv/bin/python}" scripts/cmp3.py work/w3/clay/f$f.jpg $f 0 0 960 540 work/w3/cmp_f$f.jpg 540 & done; wait
