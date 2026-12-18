"""Train one grasp detector.

Example:
  python train.py --root data/cornell --modality rgb   --split object --fold 0 --out runs/rgb_f0
  python train.py --root data/cornell --modality rgbd  --split object --fold 0 --out runs/rgbd_f0
  python train.py --root data/cornell --modality rgbdm --mask-aug --split object --fold 0 --out runs/rgbdm_aug_f0
"""
import argparse, json, os, time

import numpy as np
import torch
from torch.utils.data import DataLoader

from grasp15.data import CornellGrasp, find_samples, split_samples
from grasp15.evaluation import evaluate
from grasp15.model import build_detector, count_parameters, grasp_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--modality", default="rgbd", choices=["rgb", "d", "rgbd", "rgbdm"])
    ap.add_argument("--split", default="object", choices=["image", "object"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--mask-aug", action="store_true", help="random depth masking during training")
    ap.add_argument("--fill", default="inpaint", choices=["inpaint", "zero"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=500, help="batches per epoch (sampled with replacement)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="grconv", choices=["grconv", "resnet18"],
                    help="grconv = CNN from scratch, resnet18 = ImageNet-pretrained encoder (transfer learning)")
    ap.add_argument("--no-pretrained", action="store_true", help="resnet18 without ImageNet weights (ablation)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    bases = find_samples(a.root)
    train_b, test_b = split_samples(bases, a.split, a.fold, a.folds, seed=a.seed, root=a.root)
    # hold out 10% of training objects/images for model selection (never touch the test fold)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(train_b)); nval = max(1, len(train_b) // 10)
    val_b = [train_b[i] for i in perm[:nval]]; train_b = [train_b[i] for i in perm[nval:]]
    print(f"{len(bases)} samples | train {len(train_b)} val {len(val_b)} test {len(test_b)} | device {dev}")

    ds = CornellGrasp(train_b, a.modality, a.size, augment=True, train_mask_aug=a.mask_aug, fill=a.fill)
    val = CornellGrasp(val_b, a.modality, a.size, fill=a.fill, seed=a.seed)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=a.steps_per_epoch * a.batch)
    dl = DataLoader(ds, a.batch, sampler=sampler, num_workers=a.workers, drop_last=True)
    net = build_detector(a.arch, ds.channels, pretrained=not a.no_pretrained).to(dev)
    print(f"{a.arch}: {count_parameters(net) / 1e6:.2f} M trainable parameters")
    if a.arch == "resnet18":  # fine-tune the pretrained encoder 10x more gently than the new decoder
        enc = set(map(id, net.encoder_parameters()))
        opt = torch.optim.Adam([{"params": list(net.encoder_parameters()), "lr": a.lr * 0.1},
                                {"params": [p for p in net.parameters() if id(p) not in enc]}], lr=a.lr)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a) | {"train": train_b, "val": val_b, "test": test_b},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)

    best = -1.0
    history = []
    for ep in range(a.epochs):
        net.train(); t0 = time.time(); tot = 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            loss = grasp_loss(net(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        sched.step()
        acc = evaluate(net, val, dev)["acc"]
        print(f"epoch {ep:3d} loss {tot / len(sampler):.4f} val-acc {acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
        history.append({"epoch": ep, "train_loss": tot / len(sampler), "val_acc": acc})
        json.dump(history, open(os.path.join(a.out, "history.json"), "w"), indent=1)  # for loss/accuracy curves
        if acc >= best:
            best = acc
            torch.save({"state": net.state_dict(), "in_ch": ds.channels, "modality": a.modality, "arch": a.arch,
                        "fill": a.fill, "size": a.size}, os.path.join(a.out, "best.pt"))
    print("best val acc", best)


if __name__ == "__main__":
    main()
