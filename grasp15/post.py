"""Turn network output maps into grasp rectangles."""
import numpy as np
from skimage.feature import peak_local_max
from scipy.ndimage import gaussian_filter

from .geometry import Grasp


def maps_to_grasps(out, n=1, width_scale=150.0):
    """out: (4, S, S) numpy array [q, cos2a, sin2a, w]. Returns up to n Grasps, best first."""
    q = gaussian_filter(out[0], 2.0)
    ang = 0.5 * np.arctan2(gaussian_filter(out[2], 2.0), gaussian_filter(out[1], 2.0))
    w = gaussian_filter(out[3] * width_scale, 1.0)
    peaks = peak_local_max(q, min_distance=10, threshold_abs=0.02, num_peaks=n)
    if len(peaks) == 0:
        peaks = [np.unravel_index(np.argmax(q), q.shape)]
    return [Grasp(p, ang[tuple(p)], w[tuple(p)], w[tuple(p)] / 2) for p in peaks]
