# Grasp Detection When Depth Measurements Are Incomplete

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25396165.svg)](https://doi.org/10.5281/zenodo.25396165)

Pattern Recognition course project, Project 15.
Sai Krishna Nadakuduru and Uttam Muthukrishnan.

## What this project is about

A robot that picks things up needs to know where to grab them. It usually looks with a normal colour camera (RGB) and a depth camera (D). The depth camera often fails on glass, shiny or dark objects and leaves holes in the depth image.

We wanted to find out:

1. Does adding depth help a CNN find good grasps on objects it has never seen?
2. What happens when parts of the depth image are missing?
3. Does a pretrained network (ResNet-18) do better than a small CNN trained from scratch?

We use the Cornell Grasp Dataset. The test objects are never used for training (object-wise 5-fold cross-validation).

- Kaggle notebook: https://www.kaggle.com/code/Krishna389/grasp15-incomplete-depth
- Dataset: https://www.kaggle.com/datasets/oneoneliu/cornell-grasp

## What we did

We worked on two tasks:

- **Classification:** we cut a small 96×96 patch around a grasp rectangle and the model says "good grasp" or "bad grasp". Models: a small CNN from scratch (1.2 M parameters) and ResNet-18 (11.2 M).
- **Detection (main task):** the model looks at the whole image (224×224) and draws the best grasp rectangle. A grasp counts as correct if it overlaps a true grasp by more than 25 % and the angle is off by less than 30°. Models: a GR-ConvNet-style CNN (1.9 M) and a ResNet-18 U-Net (3.6 M).

To test missing depth, we removed 0 % to 100 % of the depth pixels in four ways: random pixels, blocks, edges and the object itself. We also tried a simple fix: during training we randomly remove depth, and we give the model an extra channel that says which depth pixels are missing (the "validity mask").

## Results

**Detection, 5 folds, 20 epochs** (accuracy in %, average over 5 folds):

| Model | Full depth | No depth at all | Average over all levels (worst pattern) |
|---|---|---|---|
| RGB only | 87.8 ± 3.5 | 87.8 | 87.8 |
| RGB-D | 87.0 ± 3.1 | 86.8 | 86.0 (object) |
| RGB-D + depth removed during training | 86.8 ± 2.6 | 85.3 | 86.3 (object) |
| RGB-D + validity mask + depth removed during training | 88.0 ± 3.4 | 88.4 | 87.7 (edge) |

What we see:
- On Cornell, depth does not help much. The objects are single items on a plain table, so colour is already enough.
- The validity-mask model holds up best when depth is missing. It is never more than about 0.6 points below RGB only. The other two RGB-D models drop by up to 2.8 points.
- The results change by 3–4 points from fold to fold, which is more than the differences between models. So these are trends, not proven differences.

**Classification and detection on fold 0 only** (the run saved in the notebook; an earlier run is in brackets):

| Model | Classification | Detection |
|---|---|---|
| Small CNN, RGB | 95.5 % (95.1 %) | 88.6 % (85.2 %) |
| Small CNN, RGB-D + validity mask | 94.7 % (94.2 %) | 86.4 % (88.6 %) |
| ResNet-18, RGB | 96.7 % (97.7 %) | not run |
| ResNet-18, RGB-D + validity mask | 97.7 % (97.3 %) | 89.8 % (94.9 %) |

- ResNet-18 beats the small CNN in both runs. For detection the difference is not significant (McNemar test, Holm-corrected p = 0.72; earlier run p = 0.087).
- RGB vs. RGB-D + validity mask: the winner changes between the two runs, so fold 0 alone can't tell us which is better.

![Accuracy vs. missing depth](results/masking_curves.png)

Where to find the numbers:
- `results/` and `figures/`: the reported run and the 5-fold results
- `results/earlier_run/`: the earlier run
- `outputs/`: not in the repository; the notebook creates it when you run it (tables and model files)

## Folders

```
notebooks/grasp15_phase2.ipynb   main notebook, runs everything (works on Kaggle)
grasp15/                         our Python code
    data.py           loads Cornell, crops images, makes the object-wise splits
    masking.py        removes depth (random, block, edge, object)
    geometry.py       grasp rectangles and the "is this grasp correct" check
    model.py          detection models
    post.py           turns model output into a grasp rectangle
    evaluation.py     accuracy, McNemar test, Holm correction
    patches.py        makes the patches for classification
    classifiers.py    small CNN and ResNet-18 classifiers
    gradcam.py        Grad-CAM heatmaps
    inference.py      runs a model on one image (used by the app)
train.py, evaluate.py, plot_results.py, run_all.sh   run the full 5-fold experiment from the terminal
app/app.py           small web app to try the model
results/, figures/   saved results and plots
data/                how to download the dataset, and z.txt (which image is which object)
docs/                pipeline diagram
tests/, tools/       quick tests on a tiny fake dataset
```

## Setup

```bash
git clone https://github.com/saikrishna389/grasp15-incomplete-depth.git
cd grasp15-incomplete-depth
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset into `data/cornell/` (see `data/README.md`).
It runs on an NVIDIA GPU, an Apple Silicon Mac or a CPU (slow). We used Python 3.9–3.13 and PyTorch 2.

## How to run

**Notebook (easiest)**

- On Kaggle: open the notebook, click *Add Input* and add the dataset `oneoneliu/cornell-grasp`. In *Settings*, turn on a **GPU** and **Internet**. Then click *Run All*.
- On your own computer: `jupyter notebook notebooks/grasp15_phase2.ipynb`, then *Run All*.

The notebook trains 4 classifiers (about 5–10 min each on a GPU) and 3 detectors (about 25 min each on an Apple M4) on fold 0. Plots go to `figures/` and tables to `outputs/`.
- To skip detection, set `RUN_DETECTION = False` in the settings cell.
- For a quick 2-minute check that everything works, set `GRASP15_FAST=1`.

**Full 5-fold experiment (takes a whole night)**

```bash
bash run_all.sh data/cornell
python plot_results.py results/obj_fold?.csv --out results/masking_curves.png
```

One single run, for example the ResNet-18 detector on fold 0:

```bash
python train.py --root data/cornell --arch resnet18 --modality rgbdm --mask-aug --split object --fold 0 \
                --epochs 20 --workers 0 --out runs/obj/r18_rgbdm_aug_f0
python evaluate.py --runs runs/obj/*_f0 --csv results/obj_fold0.csv --per-image
```

**Web app**

```bash
python app/app.py --ckpt outputs/det_CNN_RGB-Dmask.pt
```

Open http://127.0.0.1:7860, upload an image (`pcdXXXXr.png`, and its depth file if you have it), and move the slider to remove depth. You can see how the grasp changes.

**Tests**

`python -m pytest tests/` (uses a tiny fake dataset, about 20 seconds).

## Some details

- 10 % of the training images are kept aside to pick the best model.
- Every image gets the same centre crop (320×320, then resized to 224×224). We don't crop around the true grasps, so the model can't cheat.
- Augmentation: rotation, zoom and shift for detection; random crop, flips, brightness and contrast for classification.
- After removing depth, the holes are filled in with OpenCV inpainting (Navier–Stokes).

## References

- Jiang, Moseson, Saxena. Efficient grasping from RGBD images: learning using a new rectangle representation. ICRA 2011.
- Lenz, Lee, Saxena. Deep learning for detecting robotic grasps. IJRR 2015.
- Redmon, Angelova. Real-time grasp detection using convolutional neural networks. ICRA 2015.
- Morrison, Corke, Leitner. Closing the loop for robotic grasping (GG-CNN). RSS 2018.
- Kumra, Joshi, Sahin. Antipodal robotic grasping using generative residual convolutional neural network (GR-ConvNet). IROS 2020.
- He, Zhang, Ren, Sun. Deep residual learning for image recognition. CVPR 2016.
- Sajjan et al. ClearGrasp: 3D shape estimation of transparent objects for manipulation. ICRA 2020.
- Neverova et al. ModDrop: adaptive multi-modal gesture recognition. IEEE TPAMI 2016.
- Selvaraju et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV 2017.

## License

The code is under the MIT license (see `LICENSE`). The Cornell dataset is not included and has its own terms.
