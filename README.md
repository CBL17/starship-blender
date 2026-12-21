# starship-blender

A metric 3D recreation, in Blender, of Starbase Pad 2 during the full-duration static fire of Super Heavy Booster 23.
The end goal is to match the original drone video (746 frames, one continuous shot) pixel for pixel, using a real 3D scene and a camera move alone.

**[Open the 3D viewer](https://cbl17.github.io/starship-blender/)**

![The scene in the viewer](docs/site.jpg)
![Tank farm](docs/farm.jpg)

## Status
Geometry is in place for the tower, launch mount, booster, tank farm, pump rows and pad. There are no textures or effects yet.

Good places to help:
- **Terrain:** a flat sheet with rough ponds; the real place has tidal channels, vegetation and dunes.
- **Textures and materials** for every model.
- **Late camera:** by frame 700 the booster top sits about 16 px (at 960 px wide) too high.
- **Hidden sides:** faces the drone never sees are inferred from satellite and aerial photos.
- **Effects:** frost venting, deluge, exhaust and steam.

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
