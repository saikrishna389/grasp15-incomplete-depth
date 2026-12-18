"""Progressive depth masking: simulate incomplete depth measurements.

Every function takes a raw depth image (0 = already missing) and a fraction p in [0, 1]
of the currently VALID pixels to remove, and returns a new depth image with those pixels set to 0.
Masks are deterministic given the rng, so evaluation sweeps are reproducible.
"""
import numpy as np
import cv2

STRATEGIES = ("random", "block", "edge", "object", "full")


def _remove(depth, idx_flat, k):
    out = depth.copy().reshape(-1)
    out[idx_flat[:k]] = 0.0
    return out.reshape(depth.shape)


def mask_random(depth, p, rng):
    """Independent per-pixel dropout (sensor noise / sparse returns)."""
    valid = np.flatnonzero(depth.reshape(-1) > 0)
    k = int(round(p * valid.size))
    return _remove(depth, rng.permutation(valid), k)


def mask_block(depth, p, rng, min_size=8, max_size=48):
    """Random rectangular holes until fraction p of valid pixels is gone (occlusion, specular patches)."""
    out = depth.copy()
    n_valid = int((depth > 0).sum())
    target = int(round(p * n_valid))
    h, w = depth.shape
    removed = 0
    guard = 0
    while removed < target and guard < 100000:
        bh, bw = rng.integers(min_size, max_size + 1, size=2)
        r, c = rng.integers(0, h - bh + 1), rng.integers(0, w - bw + 1)
        patch = out[r:r + bh, c:c + bw]
        removed += int((patch > 0).sum())
        patch[...] = 0.0
        guard += 1
    return out


def mask_edge(depth, p, rng=None):
    """Remove pixels closest to depth discontinuities first (stereo/ToF shadows at object boundaries)."""
    d = depth.astype(np.float32)
    valid = d > 0
    filled = cv2.inpaint(np.nan_to_num(d / max(d.max(), 1e-6)), (~valid).astype(np.uint8), 3, cv2.INPAINT_NS)
    gx = cv2.Sobel(filled, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(filled, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    edges = (mag > np.percentile(mag, 95)).astype(np.uint8)
    dist = cv2.distanceTransform(1 - edges, cv2.DIST_L2, 3)
    if rng is not None:  # tiny jitter to break ties
        dist = dist + rng.random(dist.shape).astype(np.float32) * 1e-3
    flat = dist.reshape(-1)
    order = np.argsort(flat, kind="stable")
    order = order[valid.reshape(-1)[order]]
    return _remove(depth, order, int(round(p * order.size)))


def mask_object(depth, p, rng=None):
    """Remove the nearest pixels first (objects sit above the table): mimics transparent/shiny objects
    whose depth is lost while the background survives. The hardest, most grasp-relevant case."""
    flat = depth.reshape(-1)
    valid = np.flatnonzero(flat > 0)
    order = valid[np.argsort(flat[valid], kind="stable")]
    return _remove(depth, order, int(round(p * order.size)))


def mask_full(depth, p, rng=None):
    """p >= 0.5 drops all depth, otherwise none (modality dropout)."""
    return np.zeros_like(depth) if p >= 0.5 else depth.copy()


def apply_mask(depth, strategy, p, rng):
    if p <= 0:
        return depth.copy()
    fn = {"random": mask_random, "block": mask_block, "edge": mask_edge,
          "object": mask_object, "full": mask_full}[strategy]
    return fn(depth, min(p, 1.0), rng)
