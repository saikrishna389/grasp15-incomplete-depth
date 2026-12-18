"""Grasp rectangles and the Cornell rectangle criterion."""
import numpy as np
from skimage.draw import polygon


class Grasp:
    """Oriented grasp: centre (row, col), angle (rad, image frame), width (opening), length (jaw size)."""

    def __init__(self, center, angle, width, length=None):
        self.center = np.asarray(center, dtype=float)
        self.angle = float(angle)
        self.width = float(width)
        self.length = float(length if length is not None else width / 2.0)

    @classmethod
    def from_points(cls, pts):
        """pts: 4x2 array of (row, col) corners in Cornell order. Edge p0->p1 is the gripper opening."""
        pts = np.asarray(pts, dtype=float)
        center = pts.mean(axis=0)
        dx = pts[1, 1] - pts[0, 1]
        dy = pts[1, 0] - pts[0, 0]
        angle = (np.arctan2(-dy, dx) + np.pi / 2) % np.pi - np.pi / 2
        width = np.hypot(dx, dy)
        length = np.hypot(pts[2, 1] - pts[1, 1], pts[2, 0] - pts[1, 0])
        return cls(center, angle, width, length)

    @property
    def points(self):
        xo, yo = np.cos(self.angle), np.sin(self.angle)
        y1, x1 = self.center[0] + self.width / 2 * yo, self.center[1] - self.width / 2 * xo
        y2, x2 = self.center[0] - self.width / 2 * yo, self.center[1] + self.width / 2 * xo
        return np.array([
            [y1 - self.length / 2 * xo, x1 - self.length / 2 * yo],
            [y2 - self.length / 2 * xo, x2 - self.length / 2 * yo],
            [y2 + self.length / 2 * xo, x2 + self.length / 2 * yo],
            [y1 + self.length / 2 * xo, x1 + self.length / 2 * yo],
        ])

    def iou(self, other, shape=None):
        """Jaccard index of the two rectangles, rasterised (as in GG-CNN / GR-ConvNet evaluation)."""
        p1, p2 = self.points, other.points
        hi = np.ceil(np.maximum(p1.max(0), p2.max(0))).astype(int) + 1
        lo = np.floor(np.minimum(p1.min(0), p2.min(0))).astype(int)
        shp = tuple(hi - lo)
        a = np.zeros(shp, bool); b = np.zeros(shp, bool)
        rr, cc = polygon(p1[:, 0] - lo[0], p1[:, 1] - lo[1], shp); a[rr, cc] = True
        rr, cc = polygon(p2[:, 0] - lo[0], p2[:, 1] - lo[1], shp); b[rr, cc] = True
        union = np.logical_or(a, b).sum()
        return float(np.logical_and(a, b).sum() / union) if union else 0.0


def angle_diff(a, b):
    """Smallest difference between two grasp angles (pi-periodic), in radians."""
    d = abs((a - b + np.pi / 2) % np.pi - np.pi / 2)
    return d


def rectangle_success(pred, gts, iou_thresh=0.25, angle_thresh=np.deg2rad(30)):
    """Cornell rectangle metric: success if ANY ground-truth rectangle has
    angle difference < 30 deg AND Jaccard index > 25% with the predicted grasp."""
    for gt in gts:
        if angle_diff(pred.angle, gt.angle) < angle_thresh and pred.iou(gt) > iou_thresh:
            return True
    return False
