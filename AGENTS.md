# Contributor guide (agents and humans)

## Goal
Recreate the SpaceX drone video "Full-duration static fire with Super Heavy Booster 23" (3840x2160, 23.976 fps, 746 frames, one shot)
as a real, metric 3D scene filmed by a moving camera. No compositing footage over the render.
**The video is the truth.** Published Starship dimensions are starting points; if they disagree with the footage, the footage wins.
Current focus: realistic geometry, then textures, then effects.

## Workflow
1. Fork, branch, and change one thing per PR (one model or one tool).
2. Run the checks locally **before every push**; CI runs exactly the same ones, so do not use CI to find errors:
   - `scripts/check.sh --fix` formats and lints the Python with Ruff (a second or two; version pinned in `requirements-dev.txt`).
   - `scripts/check.sh --build` also builds the scene and site. Use it whenever a model, a script or the viewer changed.
   - Once per clone: `git config core.hooksPath .githooks`, so `git push` stops if formatting or linting fails.
3. Open a PR with the template filled in: before/after images and where your numbers came from.
4. A human reviews and merges. Agents must not approve or merge PRs, or change `.github/`, unless a maintainer asked for that.

Never commit video frames, satellite tiles or other people's photos. Say plainly what you guessed and what you did not check.

## Scene
- Frame: metres, z up, origin = launch-ring axis on the ground, x right, y away from the drone. True north is not +y.
- Models: `scripts/models3/{tower,mount,booster,farm,rackfield,leftside,ground}.py`. Each has `build()` and makes one `GRP_*` empty
  (`ground.py` makes `GRP_site`). They use the helpers in `kit.py` (`box`, `beam`, `tube`, `lathe`, `tank`, `pipe`, `truss`, `rack`, `rail`, `stair`...).
- `scripts/build3.py -- out.blend [module ...]` builds all or some models and adds the animated camera. `.blend` files are generated, never committed.
- Camera: `work/w3/cams.json`, per frame `{Rt (world->camera 4x4), f, cx, cy, k1}` for a 960x540 image, f = 1950 px.
  Project: `p = Rt @ X`, `u = cx + f*px/(-pz)`, `v = cy - f*py/(-pz)`. Treat it as fixed; discuss camera changes in an issue first.
- Sun: azimuth -112.3 deg (counter-clockwise from +x), elevation 23.2 deg, measured from tank shadows.
- Facts to keep: the booster is 9 m wide with **three** grid fins 90 deg apart; the pit has 5 + 6 horizontal tanks.

## Checking against the video
The video is not in the repo. Get your own copy from SpaceX's post (https://x.com/i/status/2131794819584491979) and save it as
`reference/b23_static_fire.mp4`. You also need `ffmpeg` and `pip install -r requirements.txt`.
- `PY=python3 scripts/round3.sh` (Linux) builds, renders untextured views to `work/w3/clay/`, and writes `work/w3/cmp_f{1,300,700}.jpg` (video | render | blend).
  An optional argument adds views: `"name:x,y,z,tx,ty,tz,fov ..."`.
- `python3 scripts/cmp3.py render.jpg frame x0 y0 x1 y1 out.jpg` zooms in on a region (960-px units).
- `scripts/w3.py` measures: `on(frame, (u,v), axis, value)` puts a pixel on a plane; `solve(...)` triangulates from several frames; `vid(frame, X)` projects.
- Check early, middle and late frames. A fit that only used early frames once hid a tank farm that was 29 m too deep.

## Code style
Ruff's formatter decides layout. One statement per line, explicit imports (no `import *`), and names a stranger can follow.
A cleanup PR must not move geometry: say how you compared before and after.

## Machine safety
Run Blender through `scripts/blender_slot.sh` on Linux: it caps memory and limits parallel jobs.
