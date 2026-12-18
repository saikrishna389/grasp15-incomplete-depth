"""Rectangle-metric evaluation of grasp detectors and paired significance testing."""
import os
import json

import numpy as np
import torch
from scipy.stats import binomtest

from .data import CornellGrasp
from .geometry import rectangle_success
from .model import build_detector
from .post import maps_to_grasps


@torch.no_grad()
def evaluate(net, ds, dev, top_k=1, return_hits=False):
    """Top-k rectangle-metric accuracy of `net` on dataset `ds` (deterministic: rng seeded by (ds.seed, i)).
    With return_hits=True the per-image outcomes (True = correct grasp) are returned as well,
    which is what McNemar's paired test needs."""
    net.eval()
    hits, valid = [], []
    for i in range(len(ds)):
        x, gts, info = ds.sample(i)
        out = net(x[None].to(dev))[0].cpu().numpy()
        preds = maps_to_grasps(out, n=top_k)
        hits.append(bool(any(rectangle_success(p, gts) for p in preds)))
        valid.append(info.get("valid_frac", np.nan))
    res = {"acc": float(np.mean(hits)) if hits else 0.0, "n": len(hits),
           "valid_frac": float(np.nanmean(valid)) if not np.all(np.isnan(valid)) else float("nan")}
    if return_hits:
        res["hits"] = hits
    return res


def load_detector(run, dev):
    """Load best.pt + config.json written by train.py (works for old checkpoints without 'arch')."""
    ck = torch.load(os.path.join(run, "best.pt"), map_location=dev)
    net = build_detector(ck.get("arch", "grconv"), ck["in_ch"], pretrained=False).to(dev)
    net.load_state_dict(ck["state"])
    cfg = json.load(open(os.path.join(run, "config.json")))
    return net, ck, cfg


def mcnemar(hits_a, hits_b):
    """Exact McNemar test on paired per-image outcomes of two models.
    Returns the 2x2 table [[both ok, only A ok], [only B ok, both wrong]] and the two-sided p-value."""
    a, b = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    n11 = int(np.sum(a & b)); n10 = int(np.sum(a & ~b)); n01 = int(np.sum(~a & b)); n00 = int(np.sum(~a & ~b))
    disc = n10 + n01
    p = 1.0 if disc == 0 else float(binomtest(n10, disc, 0.5).pvalue)
    return np.array([[n11, n10], [n01, n00]]), p


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj
