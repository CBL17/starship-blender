#!/bin/bash
# Build the scene, render untextured checks, and compare with the reference video if you have it.
# usage: scripts/round3.sh ["name:x,y,z,tx,ty,tz,fov ..."]
cd "$(dirname "$0")/.."
scene=work/scene_w3.blend; out=work/w3/clay; log=$(mktemp)
views=${1:-farm:20,20,60,40,120,0,50 rack:95,85,45,128,132,2,45 left:-30,60,45,-70,125,2,45 all:-330,-190,190,10,50,10,45}
py() { scripts/slot.sh uv run --no-sync python "$@"; }
py scripts/build3.py -- $scene >"$log" 2>&1 || { tail -20 "$log"; exit 1; }
grep -E "BUILT|SAVED" "$log"
py scripts/clay.py -- $scene $out f1:frame=1 f300:frame=300 f700:frame=700 >"$log.1" 2>&1 & a=$!
py scripts/clay.py -- $scene $out $views >"$log.2" 2>&1 & b=$!
wait $a || { tail -20 "$log.1"; exit 1; }
wait $b || { tail -20 "$log.2"; exit 1; }
rm -f "$log" "$log.1" "$log.2"
[ -f reference/b23_static_fire.mp4 ] || { echo "no reference video: skipped the comparisons"; exit 0; }
for f in 1 300 700; do uv run --no-sync python scripts/cmp3.py $out/f$f.jpg $f 0 0 960 540 work/w3/cmp_f$f.jpg 540 & done; wait
