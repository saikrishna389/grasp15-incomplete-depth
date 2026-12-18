"""Single-image inference helpers (used by the web front end in app/app.py)."""
import cv2
import numpy as np
import torch

from .data import H, W, normalise_depth, normalise_rgb
from .masking import apply_mask
from .model import build_detector
from .post import maps_to_grasps

MODALITY_BY_CHANNELS = {3: "rgb", 1: "d", 4: "rgbd", 5: "rgbdm"}


def load_any_detector(path, dev="cpu"):
    """Load a checkpoint from train.py (dict with metadata) or from the notebook (plain state_dict)."""
    ck = torch.load(path, map_location=dev)
    state = ck["state"] if "state" in ck else ck
    arch = ck.get("arch") if "state" in ck else None
    if arch is None:
        arch = "resnet18" if any(k.startswith("stem.") for k in state) else "grconv"
    first = state["stem.0.weight"] if arch == "resnet18" else state["enc.0.weight"]
    in_ch = first.shape[1]
    net = build_detector(arch, in_ch, pretrained=False).to(dev)
    net.load_state_dict(state); net.eval()
    return net, {"arch": arch, "in_ch": in_ch, "modality": MODALITY_BY_CHANNELS[in_ch]}


def preprocess(rgb, depth, modality, size=224, crop_px=320, strategy=None, p=0.0, seed=0):
    """Same fixed centre crop and normalisation as CornellGrasp (no augmentation).
    rgb: HxWx3 uint8 (resized to 640x480 if needed); depth: HxW (0 = missing) or None.
    Returns the input tensor (C,size,size), the RGB crop for display and the depth validity fraction."""
    rgb = cv2.resize(rgb, (W, H)) if rgb.shape[:2] != (H, W) else rgb
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 0.0, size / crop_px)
    M[0, 2] += size / 2 - W / 2; M[1, 2] += size / 2 - H / 2
    rgb_c = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_LINEAR)
    chans = [] if modality == "d" else [normalise_rgb(rgb_c).transpose(2, 0, 1)]
    valid_frac = float("nan")
    if modality != "rgb":
        if depth is None:
            depth = np.zeros((H, W), np.float32)  # no depth supplied = all depth missing
        depth = cv2.resize(depth.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) if depth.shape != (H, W) else depth
        d = cv2.warpAffine(depth.astype(np.float32), M, (size, size), flags=cv2.INTER_NEAREST)
        if strategy and p > 0:
            d = apply_mask(d, strategy, p, np.random.default_rng(seed))
        dn, valid = normalise_depth(d)
        valid_frac = float(valid.mean())
        chans.append(dn[None])
        if modality == "rgbdm":
            chans.append(valid[None])
    x = torch.from_numpy(np.concatenate(chans, 0).astype(np.float32))
    return x, rgb_c, valid_frac


@torch.no_grad()
def predict(net, x, n=3, dev="cpu"):
    out = net(x[None].to(dev))[0].cpu().numpy()
    return maps_to_grasps(out, n=n), out


def draw_grasps(rgb, grasps):
    """Draw grasp rectangles (best = red, others = orange); thick side = gripper opening."""
    img = rgb.copy()
    for k, g in enumerate(grasps):
        p = g.points[:, ::-1].round().astype(np.int32)  # (x, y)
        col = (255, 0, 0) if k == 0 else (255, 165, 0)
        cv2.polylines(img, [p], True, col, 1, cv2.LINE_AA)
        cv2.line(img, tuple(p[0]), tuple(p[1]), col, 2, cv2.LINE_AA)
        cv2.line(img, tuple(p[2]), tuple(p[3]), col, 2, cv2.LINE_AA)
    return img
