"""W3 measuring kit: video cameras, RGV photo camera, satellite.

Run from the project folder; uv run --no-sync python.
"""

import json
import os
import subprocess

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

CAM = json.load(open("work/w3/cams.json"))
SAT = json.load(open("work/w3/sat.json"))
SM = np.array(SAT["M"])
SO = np.array(SAT["origin"])
LEAN = np.array(SAT["lean"])


def vid(f, X, s=1):
    c = CAM[str(f)]
    M = np.array(c["Rt"])
    p = np.atleast_2d(np.asarray(X, float)) @ M[:3, :3].T + M[:3, 3]
    z = -p[:, 2]
    return s * np.c_[c["cx"] + c["f"] * p[:, 0] / z, c["cy"] - c["f"] * p[:, 1] / z]


RG = json.load(open("work/w3/rgv.json")) if os.path.exists("work/w3/rgv.json") else None


def rgv(X, q=None):
    q = RG if q is None else q
    Y = R.from_rotvec(q[3:6]).apply(np.atleast_2d(np.asarray(X, float)) - q[:3])
    return np.c_[1000 + q[6] * Y[:, 0] / Y[:, 2], 653.5 + q[6] * Y[:, 1] / Y[:, 2]]


def sat(px, z=0):
    return SO + SM @ np.array(px, float) - LEAN * z


def sat_px(X):
    X = np.atleast_2d(np.asarray(X, float))
    return (np.linalg.inv(SM) @ (X[:, :2] + LEAN * X[:, 2:] - SO).T).T


def solve(obs, x0=(0, 0, 10), prior=None):
    """obs: list of ('v',frame,(u,v)@960) | ('r',(u,v)) | ('s',(px,py)); prior: {axis:(value,sigma)}.

    Returns xyz, residuals(px)."""

    def res(x):
        r = []
        for o in obs:
            if o[0] == "v":
                r += list(vid(o[1], x)[0] - o[2])
            elif o[0] == "r":
                r += [(a - b) / 1.5 for a, b in zip(rgv(x)[0], o[1])]
            elif o[0] == "s":
                r += [(a - b) / 3 for a, b in zip(sat_px(x)[0], o[1])]
        for a, (v, s) in (prior or {}).items():
            r.append((x[a] - v) / s)
        return r

    s = least_squares(res, np.array(x0, float), x_scale=10)
    return s.x, np.array(s.fun).round(1)


def frame(f):
    p = f"work/w3/v{f}.png"
    if not os.path.exists(p):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str((f - 1) / 23.976),
                "-i",
                "reference/b23_static_fire.mp4",
                "-frames:v",
                "1",
                p,
            ]
        )
    return cv2.imread(p)


def grid(im, x0, y0, x1, y1, s, g, out, lab=1.0):
    """crop + scale with tick labels; lab: label = px*lab (e.g. .25 to label 4K crops in 960 px units)"""
    c = cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for x in range(-(-x0 // g) * g, x1, g):
        u = int((x - x0) * s)
        cv2.line(c, (u, 0), (u, 14), (0, 0, 255), 2)
        cv2.putText(c, "%g" % (x * lab), (u + 2, 26), 0, 0.5, (0, 0, 255), 1)
    for y in range(-(-y0 // g) * g, y1, g):
        v = int((y - y0) * s)
        cv2.line(c, (0, v), (14, v), (0, 0, 255), 2)
        cv2.putText(c, "%g" % (y * lab), (16, v + 4), 0, 0.5, (0, 0, 255), 1)
    if out:
        cv2.imwrite(out, c)
    return c


def satw(x0, x1, y0, y1, res, out, gs=10, z=0):
    """satellite resampled into W3 (apparent position of things at height z)"""
    X, Y = np.meshgrid(np.arange(x0, x1, res), np.arange(y1, y0, -res))
    p = sat_px(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)]).astype(np.float32)
    im = cv2.remap(
        cv2.imread("reference/satellite_pad2.png"),
        p[:, 0].reshape(X.shape),
        p[:, 1].reshape(X.shape),
        cv2.INTER_CUBIC,
    )
    for g in np.arange(np.ceil(x0 / gs) * gs, x1, gs):
        u = int((g - x0) / res)
        cv2.line(im, (u, 0), (u, im.shape[0]), (0, 200, 255), 1)
        cv2.putText(im, f"{g:.0f}", (u + 2, 12), 0, 0.45, (0, 0, 255), 1)
    for g in np.arange(np.ceil(y0 / gs) * gs, y1, gs):
        v = int((y1 - g) / res)
        cv2.line(im, (0, v), (im.shape[1], v), (0, 200, 255), 1)
        cv2.putText(im, f"{g:.0f}", (2, v - 2), 0, 0.45, (0, 0, 255), 1)
    cv2.imwrite(out, im)
    return im


def zat(f, v, x=0, y=0):
    """height of the point on the vertical line (x,y) seen at image row v (960 px units) in video frame f"""
    from scipy.optimize import brentq

    return brentq(lambda z: vid(f, [x, y, z])[0][1] - v, -30, 200)


def on(f, uv, axis, val):
    """video pixel (960 units) -> point on plane axis=val"""
    c = CAM[str(f)]
    M = np.array(c["Rt"])
    C = -M[:3, :3].T @ M[:3, 3]
    d = M[:3, :3].T @ np.array([(uv[0] - c["cx"]) / c["f"], -(uv[1] - c["cy"]) / c["f"], -1.0])
    i = "xyz".index(axis)
    return C + d * (val - C[i]) / d[i]


def ron(uv, axis, val):
    """RGV photo pixel -> point on plane axis=val"""
    q = RG
    d = R.from_rotvec(q[3:6]).inv().apply([(uv[0] - 1000) / q[6], (uv[1] - 653.5) / q[6], 1.0])
    C = np.array(q[:3])
    i = "xyz".index(axis)
    return C + d * (val - C[i]) / d[i]
