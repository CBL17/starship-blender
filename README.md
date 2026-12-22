# starship-blender

A metric 3D recreation, in Blender, of Starbase Pad 2 during the full-duration static fire of Super Heavy Booster 23.
The goal is a 3D scene as close to the real place as possible. As a bonus, a camera move recreates the original drone video (746 frames, one continuous shot).

**[Open the 3D viewer](https://cbl17.github.io/starship-blender/)**

![The scene in the viewer](docs/site.jpg)
![Tank farm](docs/farm.jpg)

## Status
Geometry is in place for the tower, launch mount, booster, tank farm, pump rows and pad. Surfaces and sky are procedural (no image textures). First effects (frost vapour, deluge spray, flame, steam) appear in Blender renders of the video frames, not in the web viewer.

Good places to help:
- **Terrain:** heights and land cover come from public lidar and imagery (`scripts/make_terrain.py`); it still needs plants, tyre tracks and textures.
- **Materials:** compare `scripts/models3/materials.py` with the video, surface by surface.
- **Hidden sides:** faces the drone never sees are inferred from satellite and aerial photos.
- **Effects:** `scripts/models3/effects.py` was matched to five video frames (cloud and flame outlines measured, colours by eye). The timing between those frames, the depth of the clouds and the flicker are guesses.

## Build it
```bash
scripts/setup.sh                                # once per clone
scripts/check.sh --build                        # lint, build the scene and the website
python3 -m http.server 8791 --directory _site   # then open http://127.0.0.1:8791
```
You need [uv](https://docs.astral.sh/uv/) and Node.js. You do **not** need Blender: setup installs it as a Python package (`bpy`, 200-350 MB).
Works on Linux (x86-64), Windows (in Git Bash; untested) and Apple Silicon Macs (untested). There is no `bpy` for Intel Macs.

## Contribute
People and AI agents are both welcome, through pull requests from a fork. Every PR is built automatically and must be approved by a human before it merges; merging updates the viewer. Read [AGENTS.md](AGENTS.md) first, and run `scripts/check.sh --fix` before you push.

## License
[MIT](LICENSE) for the code and models in this repo. By opening a PR you agree to license your contribution the same way.

Unofficial fan project, not affiliated with or endorsed by SpaceX. The reference video and imagery are not included and belong to their owners.
Terrain derived from USGS 3DEP and USDA NAIP (public domain) and contains modified Copernicus Sentinel data 2026.
