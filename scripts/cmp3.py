"""video crop | render crop | 50% blend.

uv run --no-sync python scripts/cmp3.py render.jpg frame x0 y0 x1 y1 (960-px units) out.jpg [height]"""

import sys

import cv2
import numpy as np

from w3 import frame

r, f = sys.argv[1], int(sys.argv[2])
x0, y0, x1, y1 = map(float, sys.argv[3:7])
H = int(sys.argv[8]) if len(sys.argv) > 8 else 900
v = frame(f)
b = cv2.imread(r)


def c(i):
    s = i.shape[1] / 960
    q = i[int(y0 * s) : int(y1 * s), int(x0 * s) : int(x1 * s)]
    return cv2.resize(
        q,
        (int(H * (x1 - x0) / (y1 - y0)), H),
        interpolation=cv2.INTER_AREA if q.shape[0] > H else cv2.INTER_CUBIC,
    )


a, b = c(v), c(b)
cv2.imwrite(sys.argv[7], np.hstack([a, b, cv2.addWeighted(a, 0.5, b, 0.5, 0)]))
