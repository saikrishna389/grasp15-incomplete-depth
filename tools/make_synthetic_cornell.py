"""Create a tiny SYNTHETIC dataset in Cornell format, only for testing that the code runs
(e.g. in CI or before downloading the real data). Results on it mean nothing.

  python tools/make_synthetic_cornell.py --out data/synthetic --n 60
"""
import argparse
import os

import cv2
import numpy as np


def rect_points(cx, cy, angle, opening, jaw):
    """Corners (x, y) in Cornell order: p0->p1 is the gripper opening."""
    u = np.array([np.cos(angle), -np.sin(angle)]); v = np.array([np.sin(angle), np.cos(angle)])
    c = np.array([cx, cy]); a, b = opening / 2 * u, jaw / 2 * v
    return [c - a - b, c + a - b, c + a + b, c - a + b]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    z = []
    for i in range(a.n):
        folder = os.path.join(a.out, f"{i // 50 + 1:02d}"); os.makedirs(folder, exist_ok=True)
        base = os.path.join(folder, f"pcd{i:04d}")
        obj = i // 4  # 4 images per object
        img = np.full((480, 640, 3), 200, np.uint8) + rng.integers(0, 20, (480, 640, 3), dtype=np.uint8)
        depth = np.full((480, 640), 650.0, np.float32) + rng.normal(0, 1, (480, 640)).astype(np.float32)
        cx, cy = 320 + rng.uniform(-60, 60), 240 + rng.uniform(-40, 40)
        ang = rng.uniform(-np.pi / 2, np.pi / 2); L, Wd = rng.uniform(80, 140), rng.uniform(25, 45)
        colour = tuple(int(c) for c in rng.integers(0, 150, 3))
        box = cv2.boxPoints(((cx, cy), (L, Wd), -np.rad2deg(ang))).astype(np.int32)
        cv2.fillPoly(img, [box], colour)
        m = np.zeros((480, 640), np.uint8); cv2.fillPoly(m, [box], 1)
        depth[m > 0] -= 40.0
        depth[rng.random((480, 640)) < 0.03] = 0  # native holes
        cv2.imwrite(base + "r.png", img[:, :, ::-1])
        cv2.imwrite(base + "d.tiff", depth)
        pos, neg = [], []
        for t in np.linspace(-0.3, 0.3, 3) * L:  # good: across the short side
            px, py = cx + t * np.cos(ang), cy - t * np.sin(ang)
            pos.append(rect_points(px, py, ang + np.pi / 2, Wd * 1.6, 20))
        neg.append(rect_points(cx, cy, ang, L * 1.2, 20))                 # bad: along the long side
        neg.append(rect_points(cx + 150, cy, ang + np.pi / 2, Wd * 1.6, 20))  # bad: empty table
        for name, rects in (("cpos.txt", pos), ("cneg.txt", neg)):
            with open(base + name, "w") as f:
                for r in rects:
                    for x, y in r:
                        f.write(f"{x:.2f} {y:.2f}\n")
        z.append(f"{i:04d} {obj} Object_{obj} pcdb_0000")
    with open(os.path.join(a.out, "z.txt"), "w") as f:
        f.write("\n".join(z) + "\n")
    print("wrote", a.n, "synthetic images to", a.out)


if __name__ == "__main__":
    main()
