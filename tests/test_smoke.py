"""Smoke test on a tiny synthetic dataset:  python -m pytest tests/  (about 1 minute on a CPU)."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args, cwd=ROOT):
    subprocess.run([sys.executable, *args], cwd=cwd, check=True)


def test_pipeline(tmp_path):
    data = tmp_path / "syn"
    run("tools/make_synthetic_cornell.py", "--out", str(data), "--n", "40")
    os.environ["GRASP15_ZTXT"] = str(data / "z.txt")
    for arch, mod in [("grconv", "rgb"), ("resnet18", "rgbdm")]:
        run("train.py", "--root", str(data), "--arch", arch, "--modality", mod, "--no-pretrained", "--mask-aug",
            "--epochs", "1", "--steps-per-epoch", "2", "--batch", "2", "--workers", "0", "--out", str(tmp_path / f"{arch}_{mod}"))
    run("evaluate.py", "--runs", str(tmp_path / "grconv_rgb"), str(tmp_path / "resnet18_rgbdm"), "--strategies", "object",
        "--levels", "0", "1", "--csv", str(tmp_path / "res.csv"), "--per-image")
    assert (tmp_path / "res_per_image.csv").exists()


def test_rectangle_metric_oracle():
    sys.path.insert(0, ROOT)
    import numpy as np
    from grasp15.geometry import Grasp, rectangle_success
    g = Grasp((100, 100), 0.3, 40, 20)
    assert rectangle_success(g, [g])
    assert not rectangle_success(Grasp((100, 100), 0.3 + np.pi / 2, 40, 20), [g])
