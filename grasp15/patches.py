"""Task B: grasp-rectangle CLASSIFICATION (graspable vs. not graspable).

Cornell labels every image with hand-made POSITIVE rectangles (pcdXXXXcpos.txt, good grasps) and
NEGATIVE rectangles (pcdXXXXcneg.txt, grasps that would fail). Following Jiang et al. (2011) and
Lenz et al. (2015), each rectangle is cut out of the image as a rectangle-aligned patch, rotated so
that the gripper opening is horizontal, and a CNN decides whether it is a good grasp.
This gives a genuine two-class image-classification problem with a confusion matrix, ROC curve and
classification report, using the same images, object-wise splits and depth masking as the detector.
"""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .data import image_number, normalise_depth, read_depth, read_grasps, z_files
from .geometry import Grasp
from .masking import STRATEGIES, apply_mask

CLASS_NAMES = ["not graspable", "graspable"]  # label 0 = negative rectangle, 1 = positive rectangle
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def rect_affine(g, out, margin):
    """2x3 affine matrix mapping image (x=col, y=row) to an out x out patch in which the grasp
    rectangle is centred, its opening axis is horizontal, and it fills 1/margin of the patch."""
    th = g.angle
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])  # opening direction -> +x
    w, l = max(g.width, 5.0), max(g.length, 5.0)
    S = np.diag([out / (margin * w), out / (margin * l)])
    A = S @ R
    c = np.array([g.center[1], g.center[0]])  # (x, y)
    t = np.array([out / 2, out / 2]) - A @ c
    return np.hstack([A, t[:, None]]).astype(np.float32)


def load_object_names(root):
    """{image_no: object name} from z.txt (column 3), e.g. 'Scissors'."""
    names = {}
    for f in z_files(root):
        for line in open(f):
            p = line.split()
            if len(p) >= 3 and p[0].isdigit():
                names[int(p[0])] = p[2]
    return names


def extract_patches(bases, out=104, margin=1.4, root=None, cache=None, verbose=True):
    """Cut every positive and negative rectangle of every image into an out x out patch.
    Returns a dict of numpy arrays: rgb (N,out,out,3 uint8), depth (N,out,out float32, 0 = missing),
    label (N,), image (N, image number), base_idx (N, index into `bases`), object (N, name)."""
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    names = load_object_names(root) if root else {}
    have_neg = any(os.path.exists(b + "cneg.txt") for b in bases)
    if not have_neg:
        print("WARNING: no pcdXXXXcneg.txt files found; negatives are made by rotating each positive "
              "rectangle by 90 degrees (a standard substitute). Use a mirror with cneg files if possible.")
    rgbs, deps, labels, imgs, idxs = [], [], [], [], []
    for k, b in enumerate(bases):
        rgb = cv2.cvtColor(cv2.imread(b + "r.png"), cv2.COLOR_BGR2RGB)
        depth = read_depth(b).astype(np.float32)
        pos = [Grasp.from_points(p) for p in read_grasps(b + "cpos.txt")]
        if have_neg:
            neg = [Grasp.from_points(p) for p in read_grasps(b + "cneg.txt")] if os.path.exists(b + "cneg.txt") else []
        else:
            neg = [Grasp(g.center, g.angle + np.pi / 2, g.width, g.length) for g in pos]
        for grasps, lab in ((pos, 1), (neg, 0)):
            for g in grasps:
                M = rect_affine(g, out, margin)
                rgbs.append(cv2.warpAffine(rgb, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
                deps.append(cv2.warpAffine(depth, M, (out, out), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT))
                labels.append(lab); imgs.append(image_number(b)); idxs.append(k)
        if verbose and (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(bases)} images, {len(labels)} rectangles")
    d = {"rgb": np.stack(rgbs), "depth": np.stack(deps).astype(np.float32), "label": np.array(labels, np.int64),
         "image": np.array(imgs), "base_idx": np.array(idxs),
         "object": np.array([names.get(i, "unknown") for i in imgs])}
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.savez(cache, **d)
    return d


class GraspPatchDataset(Dataset):
    """
    arrays:   output of extract_patches;  indices: which patches belong to this split
    modality: 'rgb' (3 ch), 'rgbd' (4 ch) or 'rgbdm' (5 ch = RGB + depth + depth-validity mask)
    augment:  random crop (+-4 px shift), horizontal/vertical flips (a parallel gripper is symmetric),
              brightness/contrast jitter
    mask_strategy / mask_p: fixed depth masking for evaluation sweeps (seeded per patch -> reproducible)
    train_mask_aug: random strategy and fraction p ~ U(0,1) per patch during training (robust training)
    """

    def __init__(self, arrays, indices, modality="rgbdm", size=96, augment=False, mask_strategy=None,
                 mask_p=0.0, train_mask_aug=False, seed=0):
        self.a, self.idx = arrays, np.asarray(indices)
        self.modality, self.size, self.augment = modality, size, augment
        self.mask_strategy, self.mask_p, self.train_mask_aug, self.seed = mask_strategy, mask_p, train_mask_aug, seed

    @property
    def channels(self):
        return {"rgb": 3, "rgbd": 4, "rgbdm": 5}[self.modality]

    def __len__(self):
        return len(self.idx)

    def labels(self):
        return self.a["label"][self.idx]

    def __getitem__(self, i):
        j = self.idx[i]
        rgb, depth = self.a["rgb"][j], self.a["depth"][j]
        rng = np.random.default_rng() if (self.augment or self.train_mask_aug) else np.random.default_rng((self.seed, int(j)))
        full, s = rgb.shape[0], self.size
        if self.augment:
            r0, c0 = rng.integers(0, full - s + 1, size=2)
        else:
            r0 = c0 = (full - s) // 2
        rgb = rgb[r0:r0 + s, c0:c0 + s].astype(np.float32) / 255.0
        depth = depth[r0:r0 + s, c0:c0 + s].copy()
        if self.augment:
            if rng.random() < 0.5:
                rgb, depth = rgb[:, ::-1], depth[:, ::-1]
            if rng.random() < 0.5:
                rgb, depth = rgb[::-1], depth[::-1]
            rgb = np.clip((rgb - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
        chans = [((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)]   # ImageNet normalisation
        if self.modality != "rgb":
            depth = np.ascontiguousarray(depth)
            strategy, p = self.mask_strategy, self.mask_p
            if self.train_mask_aug:
                strategy = rng.choice(STRATEGIES)
                p = rng.uniform(0, 1) if rng.random() < 0.8 else 0.0
            if strategy and p > 0:
                depth = apply_mask(depth, strategy, p, rng)
            dn, valid = normalise_depth(depth, "inpaint")
            chans.append(dn[None])
            if self.modality == "rgbdm":
                chans.append(valid[None])
        x = np.concatenate(chans, 0).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x)), int(self.a["label"][j])
