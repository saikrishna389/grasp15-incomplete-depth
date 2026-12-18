# Grasp Detection When Depth Measurements Are Incomplete

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25396165.svg)](https://doi.org/10.5281/zenodo.25396165)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Pattern Recognition course project (Project 15, IEEE SEA 2027 CNN project catalogue, Track 02: robot perception and manipulation).

**Question.** Does a CNN grasp detector that uses depth (RGB-D) beat one that uses only colour (RGB) on *objects it has never seen*, and what happens when part of the depth image is missing, as it is for transparent, shiny or dark objects?

We train CNNs on the **Cornell Grasp Dataset**, test them on unseen objects (object-wise 5-fold cross-validation), progressively remove 0–100 % of the depth pixels with four realistic failure patterns, and test a cheap robustness recipe: **depth-masking augmentation plus a depth-validity input channel**. Every experiment compares a **CNN trained from scratch** with an **ImageNet-pretrained ResNet-18 (transfer learning)**.

| Kaggle notebook | Dataset | Proposal |
|---|---|---|
| [Kaggle notebook](https://www.kaggle.com/code/Krishna389/grasp15-incomplete-depth) | [Cornell Grasp (Kaggle mirror)](https://www.kaggle.com/datasets/oneoneliu/cornell-grasp) | [`docs/Phase2_Proposal.docx`](docs/Phase2_Proposal.docx) |

---

## Two tasks on the same data

| | Task B: grasp-rectangle **classification** | Task C: grasp **detection** (main task) |
|---|---|---|
| Input | 96×96 patch cut out along a candidate grasp rectangle | whole image, 224×224 centre crop |
| Output | *graspable* vs. *not graspable* (2 classes) | best grasp rectangle (centre, angle, width) |
| Labels | Cornell positive / negative rectangles | Cornell positive rectangles |
| Metric | accuracy, precision, recall, F1, ROC-AUC, confusion matrix | rectangle criterion: IoU > 25 % and angle error < 30° |
| From scratch | `SmallCNN` (4 conv blocks, 1.2 M parameters) | GR-ConvNet-style generative CNN (1.9 M) |
| Transfer learning | ResNet-18, ImageNet weights (11.2 M) | ResNet-18 encoder + U-Net decoder (3.6 M) |

## Results so far (detection, 5 object-wise folds, 20 epochs)

Top-1 rectangle accuracy (%) on unseen objects, mean over 5 folds. *Clean* = full depth, *p = 1.0* = all depth removed, *AUC* = mean accuracy over all masking levels (worst strategy shown).

| Model | Clean | p = 1.0 | AUC (worst strategy) |
|---|---|---|---|
| RGB only | 87.8 ± 3.5 | 87.8 | 87.8 |
| RGB-D | 87.0 ± 3.1 | 86.8 | 86.0 (object) |
| RGB-D, mask augmentation | 86.8 ± 2.6 | 85.3 | 86.3 (object) |
| **RGB-D + validity mask, mask augmentation** | **88.0 ± 3.4** | **88.4** | **87.7 (edge)** |

Depth adds little on Cornell (single objects on a plain table); the validity-mask model stays closest to the RGB-only baseline: its 5-fold mean is at most about 0.6 points lower at any masking level, against up to 2.8 points for each of the other two RGB-D models. Fold-to-fold spread (3–4 points) is larger than the differences, so these are trends, not significant effects. Raw numbers: [`results/`](results/), figure: [`results/masking_curves.png`](results/masking_curves.png).

**Classification and transfer learning (object-wise fold 0 only).** Test accuracy on unseen objects. The reported run is the Kaggle run whose outputs are saved in [`notebooks/grasp15_phase2.ipynb`](notebooks/grasp15_phase2.ipynb); an earlier complete run of the same experiments is shown in brackets.

| Model | Classification | Detection |
|---|---|---|
| CNN from scratch, RGB | 95.5 % (95.1 %) | 88.6 % (85.2 %) |
| CNN from scratch, RGB-D + validity mask | 94.7 % (94.2 %) | 86.4 % (88.6 %) |
| ResNet-18, RGB | 96.7 % (97.7 %) | not run |
| ResNet-18, RGB-D + validity mask | 97.7 % (97.3 %) | 89.8 % (94.9 %) |

* **Transfer learning:** ResNet-18 scores higher than the scratch CNN with the same input in both runs, but the detection gain is not significant (reported run: McNemar p = 0.36, Holm-corrected p = 0.72; earlier run: corrected p = 0.087).
* **RGB vs. RGB-D + validity mask:** the order changes between the two runs for CNN detection and for ResNet-18 classification, so fold 0 alone does not show that either input is better.

**Where the numbers are.** `results/` and `figures/` hold the reported run and the 5-fold grid; [`results/earlier_run/`](results/earlier_run/) holds the earlier run. The CSV files in `outputs/` come from another, classification-only run and are not reported.

![Accuracy vs. missing depth](results/masking_curves.png)

## Repository structure

```
├── notebooks/grasp15_phase2.ipynb   main notebook: every step from data loading to Grad-CAM (Kaggle-ready)
├── grasp15/                         Python package
│   ├── data.py          Cornell loading, crop/resize/normalisation, object-wise splits, detection targets
│   ├── masking.py       progressive depth masking: random, block, edge, object
│   ├── geometry.py      grasp rectangles and the Cornell rectangle criterion
│   ├── model.py         detectors: GR-ConvNet-style CNN and ResNet-18 transfer-learning U-Net
│   ├── post.py          output maps -> grasp rectangles
│   ├── evaluation.py    rectangle accuracy, per-image outcomes, McNemar test, Holm correction
│   ├── patches.py       Task B: rectangle-aligned patches and dataset
│   ├── classifiers.py   Task B: SmallCNN and ResNet-18 classifier
│   ├── gradcam.py       Grad-CAM
│   └── inference.py     single-image inference (used by the front end)
├── train.py / evaluate.py / plot_results.py / run_all.sh   command-line pipeline for the full 5-fold grid
├── app/app.py                       web front end (Gradio)
├── results/                         reported CSV results (5-fold grid and fold-0 Kaggle run) + main figure; earlier_run/ = previous fold-0 run
├── outputs/                         notebook output folder (CSV tables of a separate classification run)
├── figures/                         figures written by the notebook
├── data/README.md, data/z.txt       dataset information and the image-to-object map
├── docs/                            proposal document
├── tests/                           smoke tests on a synthetic dataset
├── tools/make_synthetic_cornell.py  tiny fake dataset for testing
├── requirements.txt, LICENSE, CITATION.cff, .zenodo.json
```

## Installation

```bash
git clone https://github.com/saikrishna389/grasp15-incomplete-depth.git
cd grasp15-incomplete-depth
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then download the dataset as described in [`data/README.md`](data/README.md) (into `data/cornell/`).
Works on NVIDIA GPUs (CUDA), Apple Silicon (MPS) and CPU (slow). Tested with Python 3.9–3.13 and PyTorch 2.x.

## How to run

**1. Notebook (recommended).**
* *Kaggle:* open the notebook, *Add Input* → dataset `oneoneliu/cornell-grasp`, *Settings* → Accelerator **GPU** and Internet **on**, then *Run All*.
* *Locally:* `jupyter notebook notebooks/grasp15_phase2.ipynb`, then *Run All*.

The notebook trains 4 classifiers (≈ 5–10 min each on a GPU) and 3 detectors (≈ 25 min each on an Apple M4, 20 epochs) on object-wise fold 0 and writes all figures to `figures/` and tables to `outputs/`. Set `RUN_DETECTION = False` in the configuration cell to run only the classification part. `GRASP15_FAST=1` runs a 2-minute check of the whole pipeline.

**2. Full 5-fold detection grid (command line).**

```bash
bash run_all.sh data/cornell                      # 4 models x 5 folds + masking sweeps (overnight, 20 epochs as reported)
python plot_results.py results/obj_fold?.csv --out results/masking_curves.png

# single runs, e.g. the transfer-learning detector on fold 0
python train.py --root data/cornell --arch resnet18 --modality rgbdm --mask-aug --split object --fold 0 \
                --epochs 20 --workers 0 --out runs/obj/r18_rgbdm_aug_f0
python evaluate.py --runs runs/obj/*_f0 --csv results/obj_fold0.csv --per-image
```

**3. Front end.**

```bash
python app/app.py --ckpt outputs/det_CNN_RGB-Dmask.pt     # or any runs/.../best.pt
```

Open <http://127.0.0.1:7860>, upload `pcdXXXXr.png` (and optionally its depth file), choose a masking strategy and drag the *depth removed* slider to see how the predicted grasp changes.

**4. Tests.** `python -m pytest tests/` (synthetic data, about 20 s on a CPU).

## Method in brief

* **Unseen objects:** object-wise 5-fold cross-validation using `z.txt`; 10 % of the training images (from the training objects) are held out for model selection.
* **No label leakage:** fixed 320×320 centre crop resized to 224×224 (not a crop around the ground-truth grasps).
* **Augmentation:** rotation, zoom, shift (detection); random crop, flips, brightness/contrast (classification); random depth masking for the robust models.
* **Depth masking:** a fraction *p* ∈ {0, 0.1, …, 1} of valid depth pixels is removed with `random`, `block`, `edge` or `object` patterns, then filled by Navier–Stokes inpainting. The validity mask is given as an extra channel to `rgbdm` models.
* **Evaluation:** rectangle criterion (detection); accuracy, precision, recall, F1, ROC-AUC and confusion matrix (classification); McNemar's paired test with Holm correction; Grad-CAM and error analysis.

## Citation

If you use this code, please cite it with the DOI above (see [`CITATION.cff`](CITATION.cff)).

## References

* Y. Jiang, S. Moseson, A. Saxena. *Efficient grasping from RGBD images: learning using a new rectangle representation.* ICRA 2011.
* I. Lenz, H. Lee, A. Saxena. *Deep learning for detecting robotic grasps.* IJRR 2015.
* J. Redmon, A. Angelova. *Real-time grasp detection using convolutional neural networks.* ICRA 2015.
* D. Morrison, P. Corke, J. Leitner. *Closing the loop for robotic grasping (GG-CNN).* RSS 2018.
* S. Kumra, S. Joshi, F. Sahin. *Antipodal robotic grasping using generative residual convolutional neural network (GR-ConvNet).* IROS 2020.
* K. He, X. Zhang, S. Ren, J. Sun. *Deep residual learning for image recognition.* CVPR 2016.
* S. Sajjan et al. *ClearGrasp: 3D shape estimation of transparent objects for manipulation.* ICRA 2020.
* N. Neverova et al. *ModDrop: adaptive multi-modal gesture recognition.* IEEE TPAMI 2016.
* R. R. Selvaraju et al. *Grad-CAM: visual explanations from deep networks via gradient-based localization.* ICCV 2017.

## License

Code: [MIT](LICENSE). The Cornell Grasp Dataset is not included and is subject to its own terms.
