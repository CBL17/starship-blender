"""Before/after evidence for a pull request, rendered on your own machine.

uv run --no-sync python scripts/evidence.py [options]
    (none)          compare your branch with origin/main
    --views "name:x,y,z,tx,ty,tz,fov ..."    add your own close-ups
    --publish 12    also publish to the Artifacts tab of PR 12

Finds which faces changed, aims close-ups at them, and warns about changes that no image shows.
Writes work/evidence/report.md and images. Renders show only our own models: never add video frames,
satellite tiles or photos. Publishing needs `gh extension install github/gh-pr-artifact`.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "work/evidence"
CELL = 8.0  # changed faces closer than about this many metres count as one area
MAX_AREAS = 3  # close-ups per model
FRAMES = ["f1:frame=1", "f300:frame=300", "f700:frame=700"]
VIEWS = {  # camera x,y,z, target x,y,z, field of view
    "tower": ["tower-top:-70,-85,135,-8,8,112,34", "tower-base:-95,-120,70,-6,12,42,42"],
    "mount": ["mount-trench:-68,-22,24,0,0,3,40", "mount-front:40,-150,45,-3,-10,20,45"],
    "booster": ["booster:45,-75,90,0,0,55,45"],
    "farm": ["farm:20,20,60,45,125,0,50"],
    "rackfield": ["rackfield:92,88,38,128,134,3,45"],
    "leftside": ["leftside:-30,60,45,-70,125,2,45"],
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


def pick_views(base):
    changed = run("git", "diff", "--name-only", base, "--", "scripts").splitlines()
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


def find_areas(tmp, changed):
    """Group the added, removed and moved faces of each changed model into areas, largest first."""
    old, new = np.load(f"{tmp}/before/faces.npz"), np.load(f"{tmp}/after/faces.npz")
    none, areas, skipped = np.empty((0, 11), "f"), [], {}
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


def aim(tmp, areas):
    """Fill in the camera ("view") and visible share ("seen") of every area."""
    jobs = []
    for side in ("before", "after"):
        mine = [a for a in areas if a["side"] == side]
        if mine:
            with open(f"{tmp}/{side}/areas.json", "w") as f:
                json.dump(mine, f)
            jobs.append((side, mine))
    workers(tmp, [["aim", f"{tmp}/{side}", f"{tmp}/{side}/areas.json"] for side, _ in jobs])
    for side, mine in jobs:
        with open(f"{tmp}/{side}/aimed.json") as f:
            for area, found in zip(mine, json.load(f)):
                area.update(found)


def compare(tmp, name):
    """Write a before | after sheet. Returns the share of pixels that visibly changed, in percent."""
    a, b = (cv2.imread(f"{tmp}/{side}/{name}.jpg") for side in ("before", "after"))
    share = float((np.abs(a.astype(int) - b).max(2) > 12).mean() * 100)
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
            warnings.append(f"**{group}** changed, but no face moved: only its mesh structure differs.")
        for a in mine:
            if not a["seen"] or shares[a["name"]] == 0:
                x, y, z = (round(v, 1) for v in a["center"])
                warnings.append(
                    f"**{group}**: {a['faces']} changed faces near ({x}, {y}, {z}) are not visible in their "
                    "close-up. They may be hidden inside or behind something."
                )
        if skipped.get(group):
            warnings.append(f"**{group}**: {skipped[group]} more changed areas have no close-up.")
    return warnings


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
    shown = [n for n, s in shares.items() if s > 0]
    about = {a["name"]: a for a in areas}
    for n in sorted(shown, key=lambda n: n not in about):  # automatic close-ups first
        lines += ["", f"### {n} ({shares[n]:.2f}% of pixels changed)"]
        if n in about:
            a = about[n]
            x, y, z = (round(v, 1) for v in a["center"])
            lines += [f"Aimed automatically at {a['faces']} changed faces near ({x}, {y}, {z}).", ""]
        lines.append(f"![{n}, before and after](./{n}.jpg)")
    same = [n for n in shares if n not in shown]
    if same:
        lines += ["", "No visible change in: " + ", ".join(same) + "."]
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
    dirty = bool(run("git", "status", "--porcelain", "--", "scripts", "work/w3", "work/sat"))
    views = pick_views(base) + args.views.split()
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    with tempfile.TemporaryDirectory() as tmp:
        sides = {"before": f"{tmp}/base", "after": ROOT}
        run("git", "worktree", "add", "--detach", f"{tmp}/base", base)
        try:
            for side in sides:
                os.makedirs(f"{tmp}/{side}")
            workers(tmp, [["build", repo, f"{tmp}/{side}", *views] for side, repo in sides.items()])
        finally:
            run("git", "worktree", "remove", "--force", f"{tmp}/base")
        old, new = (json.load(open(f"{tmp}/{side}/stats.json")) for side in sides)
        changed = [g for g in sorted(old.keys() | new.keys()) if old.get(g) != new.get(g)]
        areas, skipped = find_areas(tmp, changed)
        if areas:
            aim(tmp, areas)
            close = [f"{a['name']}:{a['view']}" for a in areas]
            workers(tmp, [["render", f"{tmp}/{side}", *close] for side in sides])
            views += close
        shares = {n: compare(tmp, n) for n in (v.split(":")[0] for v in views)}
    warnings = find_warnings(changed, areas, skipped, shares)
    shown = write_report(base, head, dirty, old, new, areas, warnings, shares)
    print(f"Wrote {OUT}/report.md: {len(changed)} changed models, {len(shown)} views with changes")
    for w in warnings:
        print("WARNING:", w.replace("**", ""))
    if args.publish:
        publish(args.publish, head, dirty, shown)


if __name__ == "__main__":
    main()
