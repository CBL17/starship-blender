"""Before/after evidence for a pull request, rendered on your own machine.

uv run --no-sync python scripts/evidence.py [options]
    (none)          compare your branch with origin/main
    --views "name:x,y,z,tx,ty,tz,fov ..."    add close-ups of what you changed
    --publish 12    also publish to the Artifacts tab of PR 12

Writes work/evidence/report.md and images. Renders show only our own models: never add video frames,
satellite tiles or photos. Publishing needs `gh extension install github/gh-pr-artifact`.
"""

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "work/evidence"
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


def run(*cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def group_stats():
    """Faces, size and a geometry fingerprint of every GRP_* model in the open scene."""
    import bpy
    import numpy as np

    stats = {}
    for root in sorted((o for o in bpy.data.objects if o.name.startswith("GRP_")), key=lambda o: o.name):
        faces, points, digest = 0, [], hashlib.sha256()
        for o in sorted((c for c in root.children_recursive if c.type == "MESH"), key=lambda o: o.name):
            co = np.empty(len(o.data.vertices) * 3, "f")
            o.data.vertices.foreach_get("co", co)
            loops = np.empty(len(o.data.loops), "i")
            o.data.loops.foreach_get("vertex_index", loops)
            starts = np.empty(len(o.data.polygons), "i")
            o.data.polygons.foreach_get("loop_start", starts)
            matrix = np.array(o.matrix_world, "f")
            for part in (co, loops, starts, matrix, np.array(o.color, "f")):
                digest.update(part.tobytes())
            points.append(co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
            faces += len(o.data.polygons)
        if points:
            points = np.concatenate(points)
            size = " × ".join(f"{x:.2f}" for x in points.max(0) - points.min(0))
            stats[root.name[4:]] = {"faces": faces, "size": size, "hash": digest.hexdigest()}
    return stats


def worker(repo, out, views):
    """Build the scene of one checkout and render it. Runs in its own process."""
    os.chdir(repo)
    sys.argv = ["build3.py", "--", f"{out}/scene.blend"]
    runpy.run_path("scripts/build3.py", run_name="__main__")
    with open(f"{out}/stats.json", "w") as f:
        json.dump(group_stats(), f)
    sys.argv = ["clay.py", "--", out, *views]
    runpy.run_path(f"{ROOT}/scripts/clay.py", run_name="__main__")


def pick_views(base):
    changed = run("git", "diff", "--name-only", base, "--", "scripts").splitlines()
    names = {os.path.basename(p)[:-3] for p in changed if p.startswith("scripts/models3/")}
    if names - set(VIEWS):  # kit.py or a new file: anything may have moved
        names = set(VIEWS)
    return FRAMES + [v for n in VIEWS if n in names for v in VIEWS[n]]


def compare(before, after, path):
    """Write a before | after sheet. Returns the share of pixels that visibly changed, in percent."""
    import cv2
    import numpy as np

    a, b = cv2.imread(before), cv2.imread(after)
    share = float((np.abs(a.astype(int) - b).max(2) > 12).mean() * 100)
    for image, label in ((a, "BEFORE"), (b, "AFTER")):
        cv2.rectangle(image, (0, 0), (190, 46), (0, 0, 0), -1)
        cv2.putText(image, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.imwrite(path, np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return share


def write_report(base, head, dirty, old, new, shares):
    lines = [
        "## Before and after",
        f"Base `{base[:10]}`, this change `{head[:10]}`{' **plus uncommitted edits**' if dirty else ''}.",
        "Untextured renders made on the contributor's machine, not by GitHub. "
        "To check them: check out the branch and run `uv run --no-sync python scripts/evidence.py`.",
        "",
        "| Model | Geometry | Faces | Size x, y, z (m) |",
        "|---|---|---|---|",
    ]
    for g in sorted(old.keys() | new.keys()):
        a, b = old.get(g), new.get(g)
        state = "added" if not a else "**removed**" if not b else "same" if a == b else "**changed**"
        a, b = a or {"faces": 0, "size": "-"}, b or {"faces": 0, "size": "-"}
        cells = [f"{a[k]}" if a[k] == b[k] else f"{a[k]} → {b[k]}" for k in ("faces", "size")]
        lines.append(f"| {g} | {state} | {cells[0]} | {cells[1]} |")
    shown = [n for n, s in shares.items() if s > 0]
    for n in shown:
        lines += ["", f"### {n} ({shares[n]:.2f}% of pixels changed)", f"![{n}, before and after](./{n}.jpg)"]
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
    if sys.argv[1:2] == ["--worker"]:
        return worker(sys.argv[2], sys.argv[3], sys.argv[4:])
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
        run("git", "worktree", "add", "--detach", f"{tmp}/base", base)
        try:
            jobs = []
            for side, repo in (("before", f"{tmp}/base"), ("after", ROOT)):
                os.makedirs(f"{tmp}/{side}")
                cmd = ["scripts/slot.sh", sys.executable, "scripts/evidence.py", "--worker", repo]
                log = open(f"{tmp}/{side}.log", "w+")
                job = subprocess.Popen([*cmd, f"{tmp}/{side}", *views], stdout=log, stderr=subprocess.STDOUT)
                jobs.append((side, job, log))
            failed = False
            for side, job, log in jobs:
                if job.wait():
                    log.seek(0)
                    print(f"{side} failed:\n" + "".join(log.readlines()[-20:]), file=sys.stderr)
                    failed = True
                log.close()
            if failed:
                sys.exit(1)
            old, new = (json.load(open(f"{tmp}/{side}/stats.json")) for side in ("before", "after"))
            names = [v.split(":")[0] for v in views]
            shares = {
                n: compare(f"{tmp}/before/{n}.jpg", f"{tmp}/after/{n}.jpg", f"{OUT}/{n}.jpg") for n in names
            }
        finally:
            run("git", "worktree", "remove", "--force", f"{tmp}/base")
    shown = write_report(base, head, dirty, old, new, shares)
    print(f"Wrote {OUT}/report.md with {len(shown)} changed views")
    if args.publish:
        publish(args.publish, head, dirty, shown)


if __name__ == "__main__":
    main()
