"""Before/after evidence for a pull request, rendered on your own machine.

uv run --no-sync python scripts/evidence.py [options]
    (none)          compare your branch with origin/main
    --views "name:x,y,z,tx,ty,tz,fov ..."    add your own close-ups
    --publish 12    also publish to the Artifacts tab of PR 12

Rule: a false alarm is fine, a missed change is not. So a built scene is only reused when the hash of every
tracked file in its commit, of the recording script and of the Blender version all match.

If every model hash matches, it says so and renders nothing. Otherwise it finds which faces changed, aims
close-ups at them, and warns about changes that no image shows.
Writes work/evidence/report.md and images. Renders show only our own models: never add video frames,
satellite tiles or photos. Publishing needs `gh extension install github/gh-pr-artifact`.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "work/evidence"
CACHE = "work/evidence_cache"
KEEP = 6  # built scenes to keep, about 10 MB each
REST = "everything else"  # same as in evidence_worker.py
UPGRADE_WARNING = (
    "**Package versions** changed. Both sides were built with the versions installed now, "
    "so differences caused by an upgrade are not shown."
)
CANNOT_CHANGE_SCENE = ("docs/", "viewer/", ".github/", ".githooks/", "LICENSE", ".gitignore")
CELL = 8.0  # changed faces closer than about this many metres count as one area
MAX_AREAS = 3  # close-ups per model
FRAMES = ["f1:frame=1", "f300:frame=300", "f700:frame=700"]
VIEWS = {  # camera x,y,z, target x,y,z, field of view
    "tower": ["tower-top:-70,-85,135,-8,8,112,34", "tower-base:-95,-120,70,-6,12,42,42"],
    "mount": ["mount-trench:-68,-22,24,0,0,3,40", "mount-front:40,-150,45,-3,-10,20,45"],
    "booster": ["booster:45,-75,90,0,0,55,45"],
    "farm": ["farm:20,20,60,45,125,0,50"],
    "rackfield": ["rackfield:92,88,38,128,134,3,45"],
    "farm1": [
        "farm1_yard:457.7,152.6,32,405.1,196.4,1,45",
        "farm1_stations:407.0,164.3,7,389.6,180.9,2,45",
        "farm1_risers:388.4,234.0,13,374.7,212.5,5,40",
        "farm1_exchanger:365.7,214.8,4.6,361.5,207.9,2,60",
        "farm1_lowrack:347.3,172.4,17,354.3,202.1,4,45",
        "farm1_skids:279.5,149.7,9,266.8,160.1,2.5,45",
        "farm1_lane:376.4,264.4,22,318.7,215.4,2,45",
        "farm1_layby:215.0,223.9,18,206.7,186.2,2,50",
    ],
    "leftside": ["leftside:-30,60,45,-70,125,2,45"],
    "buildings": [
        "buildings:-60,70,60,28,145,2,50",
        "buildings-hall:52,95,38,66,160,5,60",
        "buildings-road:-30,215,45,35,145,2,55",
        "buildings-bay:66,142,14,72,154,6.5,55",
        "buildings-coolers:37,140,9,43,160,3,60",
        "buildings-black:14,122,16,19,147,5,50",
        "buildings-control:0,118,10,14,131,5,50",
        "buildings-shelters:-24,112,13,-8,128,3.5,45",
        "buildings-block:-60,140,10,-49,124,1.5,50",
    ],
    "tower1": [
        "tower1:278.5,-22,75,324.5,75,60,75",
        "tower1-base:388.5,23,48,328.5,71,16,45",
        "tower1-house:300,20,30,318,60,5,45",
        "tower1-top:388.5,-2,165,326.5,73,128,30",
    ],
    "apron": [
        "apron-basin:-22,-140,38,0,-72,0,45",
        "apron-kerb:66,-74,24,32,-43,0,42",
        "apron-plates:34,48,42,8,16,0,40",
        "apron-west:-88,-52,34,-52,-4,0,50",
    ],
    "pad1": [
        "pad1:323.5,-187,190,328.5,63,0,60",
        "pad1-trench:388.5,-7,75,345.5,85,-4,50",
        "pad1-building:180.2,-26.6,26,207.2,32.4,2,42",
    ],
    "works1": [
        "works1-cranes:463.5,-57,70,343.5,78,8,55",
        "works1-store:448.5,-42,45,398.5,23,0,55",
        "works1-yellow:421.5,55,16,391.5,82,8,50",
        "works1-blue:286.5,46.6,18,256.5,78.6,6,50",
    ],
    "hopper": [
        "hopper:-62,160,16,-24,205,6,42",
        "hopper-top:6,180,27,-19.5,206,12,38",
        "hopper-lot:-20,120,75,-34,208,0,50",
    ],
    "asu": [
        "asu:570,254,55,484,321,9,45",
        "asu-frames:538,354,31,503,327,6,45",
        "asu-cooling:369,282,26,382,315,4,50",
        "asu-hall:432,282,34,470,329,8,50",
    ],
    "production": ["production:-1500,-2700,420,-2190,-2230,20,50"],
    "buildyard": ["buildyard:-2130,-2720,150,-2330,-2490,0,50"],
    "buildlot": [
        "buildlot:-2130,-2720,150,-2330,-2490,0,50",
        "buildlot-racks:-2120,-2560,30,-2190,-2545,0,55",
        "buildlot-rings:-2290,-2560,28,-2360,-2475,0,60",
    ],
    "site": [
        "beach:655,350,0.6,328,71,25,75",
        "beach-surf:668,340,0.4,740,440,-2,70",
        "beach-above:760,150,60,560,350,0,60",
    ],
    "dunes": ["dunes:625,340,4,328,71,25,75", "dunes-plants:640,335,2.2,632,350,1.2,60"],
    "shore": ["shore:-1800,-2950,330,-2120,-2350,0,60", "shore-flats:-2750,-2750,200,-2430,-2400,0,60"],
    "starfactory": ["starfactory:-1820,-2000,150,-2130,-2090,5,60"],
    "gigabay": [
        "gigabay:-1890,-2250,130,-2150,-2350,50,48",
        "gigabay-roof:-2060,-2250,230,-2155,-2350,105,45",
    ],
    "megabays": ["megabays:-2190,-2160,120,-2310,-2285,45,60"],
    "highway": ["highway:-1700,-1300,120,-2050,-2300,0,55", "highway-join:-60,60,60,-200,60,0,60"],
    "village": [
        "village:-1700,-2150,420,-2040,-1560,0,55",
        "village-street:-2235,-1800,22,-2130,-1500,0,55",
        "village-homes:-1700,-1450,60,-1860,-1300,0,50",
        "village-caravans:-2047,-1818,6,-2037,-1809,1.2,55",
    ],
    "frontage": [
        "frontage:-1870,-1760,45,-1990,-1880,0,60",
        "frontage-street:-1899,-1787,9,-2110,-1862,0,60",
        "frontage-lawn:-1925,-1822,10,-1990,-1875,0,65",
        "frontage-walk:-1954,-1925,6,-1990,-2070,0,60",
        "frontage-office:-2275,-1935,30,-2160,-1850,0,65",
    ],
    "ground": ["site:-330,-190,190,10,50,30,45"],
}


def run(*cmd):
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def workers(tmp, jobs):
    """Run evidence_worker.py jobs side by side; stop with the log if one fails."""
    running = []
    for i, args in enumerate(jobs):
        log = open(f"{tmp}/job{i}.log", "w+")
        cmd = ["scripts/slot.sh", sys.executable, "scripts/evidence_worker.py", *args]
        running.append((args, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    failed = False
    for args, job, log in running:
        if job.wait():
            log.seek(0)
            print(f"{' '.join(args[:2])} failed:\n" + "".join(log.readlines()[-20:]), file=sys.stderr)
            failed = True
        log.close()
    if failed:
        sys.exit(1)


def changed_files(base):
    """Everything that differs from base, including uncommitted and new files."""
    new = run("git", "ls-files", "--others", "--exclude-standard")
    return run("git", "diff", "--name-only", base).splitlines() + new.splitlines()


def build_scenes(tmp, sides):
    """Return the folder of each side's built scene. sides: name -> commit, or None for the working folder."""
    folders, jobs, trees = {}, [], []
    with open("scripts/evidence_worker.py", "rb") as f:
        recorder = f.read()
    for side, commit in sides.items():
        if commit is None:
            folders[side] = f"{tmp}/built-{side}"
            jobs.append(["build", ROOT, folders[side]])
            continue
        tree = run("git", "rev-parse", commit + "^{tree}")
        key = f"{tree} {version('bpy')} {version('numpy')} {sys.platform}"
        key = hashlib.sha256(key.encode() + recorder).hexdigest()[:24]
        folders[side] = f"{ROOT}/{CACHE}/{key}"
        if os.path.exists(folders[side]):
            os.utime(folders[side])
        elif not any(job[2] == f"{tmp}/new-{key}" for job in jobs):
            # build from a clean checkout, so ignored local files cannot leak in
            trees.append(f"{tmp}/tree-{side}")
            run("git", "worktree", "add", "--detach", trees[-1], commit)
            jobs.append(["build", trees[-1], f"{tmp}/new-{key}"])
    try:
        for _, _, out in jobs:
            os.makedirs(out)
        workers(tmp, jobs)
    finally:
        for tree in trees:
            run("git", "worktree", "remove", "--force", tree)
    os.makedirs(CACHE, exist_ok=True)
    for _, _, out in jobs:
        if "/new-" in out:  # copy, then rename, so an interrupted run never leaves half a scene
            final = f"{ROOT}/{CACHE}/{out.rsplit('/new-', 1)[1]}"
            part = f"{final}.{os.getpid()}"
            shutil.copytree(out, part)
            try:
                os.rename(part, final)
            except OSError:  # another run stored the same scene first
                shutil.rmtree(part)
    kept = sorted(os.scandir(CACHE), key=lambda e: e.stat().st_mtime, reverse=True)
    for old in kept[KEEP:]:
        shutil.rmtree(old.path, ignore_errors=True)
    print(f"Built {len(jobs)} scenes, reused {len(sides) - len(jobs)}")
    return folders


def pick_views(changed):
    names = {os.path.basename(p)[:-3] for p in changed if p.startswith("scripts/models3/")}
    if names - set(VIEWS):  # kit.py or a new file: anything may have moved
        names = set(VIEWS)
    return FRAMES + [v for n in VIEWS if n in names for v in VIEWS[n]]


def only_in(a, b):
    """Rows of a that are not in b."""
    if not len(a) or not len(b):
        return a
    keys = [
        np.ascontiguousarray(x).view(np.dtype((np.void, x.shape[1] * x.itemsize))).ravel() for x in (a, b)
    ]
    return a[~np.isin(*keys)]


def find_areas(built, changed):
    """Group the added, removed and moved faces of each changed model into areas, largest first."""
    old, new = (np.load(f"{built[side]}/faces.npz") for side in ("before", "after"))
    none, areas, skipped = np.empty((0, 13), "f"), [], {}
    for group in changed:
        a, b = (x[group] if group in x else none for x in (old, new))
        removed, added = only_in(a, b)[:, :3], only_in(b, a)[:, :3]
        points = np.concatenate([added, removed])
        if not len(points):
            continue
        cells, where = np.unique(np.floor(points / CELL), axis=0, return_inverse=True)
        pairs = cKDTree(cells).query_pairs(1.8, output_type="ndarray")
        links = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(cells), len(cells)))
        label = connected_components(links, directed=False)[1][where.ravel()]
        order = np.argsort(-np.bincount(label), kind="stable")
        skipped[group] = max(0, len(order) - MAX_AREAS)
        for i, k in enumerate(order[:MAX_AREAS]):
            inside = label == k
            # look at the new faces if there are any, otherwise at where the removed ones were
            side = "after" if inside[: len(added)].any() else "before"
            seen = points[: len(added)][inside[: len(added)]] if side == "after" else points[inside]
            p = points[inside]
            low, high = p.min(0), p.max(0)
            areas.append(
                {
                    "group": group,
                    "name": f"{group}-change-{i + 1}",
                    "side": side,
                    "faces": len(p),
                    "center": ((low + high) / 2).tolist(),
                    "radius": min(float(np.linalg.norm(high - low)) / 2, 200),
                    "points": seen[np.linspace(0, len(seen) - 1, min(len(seen), 60)).astype(int)].tolist(),
                }
            )
    return areas, skipped


def aim(tmp, built, areas):
    """Fill in the camera ("view") and visible share ("seen") of every area."""
    jobs = []
    for side in ("before", "after"):
        mine = [a for a in areas if a["side"] == side]
        if mine:
            with open(f"{tmp}/{side}/areas.json", "w") as f:
                json.dump(mine, f)
            jobs.append((side, mine))
    workers(tmp, [["aim", f"{built[side]}/scene.blend", f"{tmp}/{side}"] for side, _ in jobs])
    for side, mine in jobs:
        with open(f"{tmp}/{side}/aimed.json") as f:
            for area, found in zip(mine, json.load(f)):
                area.update(found)


def compare(tmp, name):
    """Write a before | after sheet. Returns the percent of pixels that differ at all, and clearly."""
    a, b = (cv2.imread(f"{tmp}/{side}/{name}.jpg") for side in ("before", "after"))
    difference = np.abs(a.astype(int) - b).max(2)
    share = float((difference > 0).mean() * 100), float((difference > 12).mean() * 100)
    for image, label in ((a, "BEFORE"), (b, "AFTER")):
        cv2.rectangle(image, (0, 0), (190, 46), (0, 0, 0), -1)
        cv2.putText(image, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.imwrite(f"{OUT}/{name}.jpg", np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return share


def find_warnings(changed, areas, skipped, shares):
    warnings = []
    for group in changed:
        mine = [a for a in areas if a["group"] == group]
        if not mine:
            what = "the world, lights or loose objects" if group == REST else "its structure"
            warnings.append(f"**{group}** changed, but no face did. Look for a change in {what}.")
        for a in mine:
            if not a["seen"] or shares[a["name"]][1] == 0:
                x, y, z = (round(v, 1) for v in a["center"])
                warnings.append(
                    f"**{group}**: {a['faces']} changed faces near ({x}, {y}, {z}) are not visible in their "
                    "close-up. They may be hidden, or differ only in material settings, "
                    "which these plain renders do not show."
                )
        if skipped.get(group):
            warnings.append(f"**{group}**: {skipped[group]} more changed areas have no close-up.")
    return warnings


def write_short_report(base, head, dirty, reason, warnings):
    """Nothing changed, so there is nothing to render."""
    text = f"## No model changed\nBase `{base[:10]}`, this change `{head[:10]}`"
    text += f"{' **plus uncommitted edits**' if dirty else ''}: {reason}. No images were rendered.\n"
    text += "".join(f"\n- {w}\n" for w in warnings)
    with open(f"{OUT}/report.md", "w") as f:
        f.write(text)
    print(f"No model changed: {reason}. Nothing rendered.")


def write_report(base, head, dirty, old, new, areas, warnings, shares):
    lines = [
        "## Before and after",
        f"Base `{base[:10]}`, this change `{head[:10]}`{' **plus uncommitted edits**' if dirty else ''}.",
        "Untextured renders made on the contributor's machine, not by GitHub. "
        "To check them: check out the branch and run `uv run --no-sync python scripts/evidence.py`.",
    ]
    if warnings:
        lines += ["", "> [!WARNING]", "> **Changes the images do not show**"]
        lines += [f"> - {w}" for w in warnings]
    lines += ["", "| Model | Geometry | Faces | Size x, y, z (m) |", "|---|---|---|---|"]
    for g in sorted(old.keys() | new.keys()):
        a, b = old.get(g), new.get(g)
        state = "added" if not a else "**removed**" if not b else "same" if a == b else "**changed**"
        a, b = a or {"faces": 0, "size": "-"}, b or {"faces": 0, "size": "-"}
        cells = [f"{a[k]}" if a[k] == b[k] else f"{a[k]} → {b[k]}" for k in ("faces", "size")]
        lines.append(f"| {g} | {state} | {cells[0]} | {cells[1]} |")
    shown = [n for n, s in shares.items() if s[0] > 0]
    about = {a["name"]: a for a in areas}
    for n in sorted(shown, key=lambda n: n not in about):  # automatic close-ups first
        lines += ["", f"### {n} ({shares[n][0]:.2f}% of pixels differ, {shares[n][1]:.2f}% clearly)"]
        if n in about:
            a = about[n]
            x, y, z = (round(v, 1) for v in a["center"])
            lines += [f"Aimed automatically at {a['faces']} changed faces near ({x}, {y}, {z}).", ""]
        lines.append(f"![{n}, before and after](./{n}.jpg)")
    same = [n for n in shares if n not in shown]
    if same:
        lines += ["", "Identical images: " + ", ".join(same) + "."]
    with open(f"{OUT}/report.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    return shown


def publish(pr, head, dirty, shown):
    if dirty:
        sys.exit("Commit your changes first, so the evidence matches a commit.")
    info = json.loads(run("gh", "pr", "view", pr, "--json", "url,headRefOid"))
    if info["headRefOid"] != head:
        sys.exit("The PR is at a different commit. Push your branch, then publish.")
    cmd = ["gh", "pr-artifact", "publish", info["url"], "--name", "before-after"]
    cmd += ["--body-file", "report.md", "--commit", head]
    for n in shown:
        cmd += ["--attach", f"./{n}.jpg"]
    subprocess.run(cmd, cwd=OUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="origin/main")
    p.add_argument("--views", default="")
    p.add_argument("--publish", metavar="PR")
    args = p.parse_args()
    os.chdir(ROOT)
    base, head = run("git", "merge-base", args.base, "HEAD"), run("git", "rev-parse", "HEAD")
    dirty = bool(run("git", "status", "--porcelain"))
    files = changed_files(base)
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    upgrade = {"uv.lock", "pyproject.toml", ".python-version"} & set(files)
    if all(f.endswith(".md") or f.startswith(CANNOT_CHANGE_SCENE) for f in files) and not args.views:
        write_short_report(base, head, dirty, "only documentation, website or GitHub files changed", [])
        if args.publish:
            publish(args.publish, head, dirty, [])
        return
    warnings = [UPGRADE_WARNING] if upgrade else []
    with tempfile.TemporaryDirectory() as tmp:
        built = build_scenes(tmp, {"before": base, "after": None if dirty else head})
        scenes = {side: f"{folder}/scene.blend" for side, folder in built.items()}
        for side in built:
            os.makedirs(f"{tmp}/{side}")
        old, new = (json.load(open(f"{folder}/stats.json")) for folder in built.values())
        changed = [g for g in sorted(old.keys() | new.keys()) if old.get(g) != new.get(g)]
        if not changed and not args.views:
            write_short_report(base, head, dirty, f"all {len(new)} model hashes match", warnings)
            if args.publish:
                publish(args.publish, head, dirty, [])
            return
        views = pick_views(files) + args.views.split()
        areas, skipped = find_areas(built, changed)
        if areas:
            aim(tmp, built, areas)
        views += [f"{a['name']}:{a['view']}" for a in areas]
        workers(tmp, [["render", scenes[side], f"{tmp}/{side}", *views] for side in built])
        shares = {n: compare(tmp, n) for n in (v.split(":")[0] for v in views)}
    warnings += find_warnings(changed, areas, skipped, shares)
    shown = write_report(base, head, dirty, old, new, areas, warnings, shares)
    print(f"Wrote {OUT}/report.md: {len(changed)} changed models, {len(shown)} views with changes")
    for w in warnings:
        print("WARNING:", w.replace("**", ""))
    if args.publish:
        publish(args.publish, head, dirty, shown)


if __name__ == "__main__":
    main()
