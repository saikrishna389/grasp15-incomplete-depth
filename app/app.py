"""Web front end: upload a Cornell-style RGB image (and optionally its depth), remove part of the depth
with a slider, and see the grasps the trained detector predicts.

  pip install gradio
  python app/app.py --ckpt outputs/det_CNN_RGB-Dmask.pt      # or runs/obj/rgbdm_aug_f0/best.pt
Then open the printed local URL (http://127.0.0.1:7860) in a browser.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from grasp15.inference import draw_grasps, load_any_detector, predict, preprocess  # noqa: E402
from grasp15.masking import STRATEGIES  # noqa: E402


def read_depth_file(path):
    if path is None:
        return None
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    if path.endswith(".txt"):
        from grasp15.data import read_pcd_depth
        return read_pcd_depth(path)
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)


def build_ui(net, meta, dev):
    import gradio as gr
    import matplotlib.cm as cm

    def run(rgb, depth_file, strategy, level, n):
        if rgb is None:
            return None, None, "Upload an RGB image first."
        depth = read_depth_file(depth_file.name if hasattr(depth_file, "name") else depth_file)
        x, rgb_c, vf = preprocess(rgb, depth, meta["modality"], strategy=strategy, p=level / 100)
        grasps, out = predict(net, x, n=int(n), dev=dev)
        quality = (cm.magma(np.clip(out[0], 0, 1))[:, :, :3] * 255).astype(np.uint8)
        g = grasps[0]
        info = (f"Model: {meta['arch']} | input: {meta['modality']} | depth valid: "
                f"{'n/a' if np.isnan(vf) else f'{vf:.0%}'}\n"
                f"Best grasp: centre (x={g.center[1]:.0f}, y={g.center[0]:.0f}) px in the 224x224 crop, "
                f"angle {np.rad2deg(g.angle):.0f} deg, opening {g.width:.0f} px, quality {out[0].max():.2f}")
        big = lambda im: cv2.resize(im, (448, 448), interpolation=cv2.INTER_NEAREST)
        return big(draw_grasps(rgb_c, grasps)), big(quality), info

    with gr.Blocks(title="Grasp detection with incomplete depth") as demo:
        gr.Markdown("# Grasp detection with incomplete depth\nUpload a Cornell image `pcdXXXXr.png` and, optionally, "
                    "its depth (`pcdXXXXd.tiff`, `.npy` or the point cloud `pcdXXXX.txt`). Use the slider to remove depth "
                    "and watch how the predicted grasp (red = best) changes.")
        with gr.Row():
            with gr.Column():
                rgb = gr.Image(type="numpy", label="RGB image")
                depth = gr.File(label="Depth (optional)")
                strategy = gr.Dropdown([s for s in STRATEGIES if s != "full"], value="object", label="Masking strategy")
                level = gr.Slider(0, 100, value=0, step=10, label="Depth removed (%)")
                n = gr.Slider(1, 5, value=3, step=1, label="Number of grasps to show")
                btn = gr.Button("Detect grasps", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Predicted grasps")
                out_q = gr.Image(label="Grasp-quality map")
                out_txt = gr.Textbox(label="Details", lines=3)
        btn.click(run, [rgb, depth, strategy, level, n], [out_img, out_q, out_txt])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="detector checkpoint (best.pt from train.py or det_*.pt from the notebook)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    net, meta = load_any_detector(a.ckpt, dev)
    print("loaded", a.ckpt, meta)
    build_ui(net, meta, dev).launch(server_port=a.port)


if __name__ == "__main__":
    main()
