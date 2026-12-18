#!/usr/bin/env bash
# Full experiment grid: 4 models x 5 object-wise folds (+ image-wise fold 0 as a sanity check vs. literature).
# Defaults reproduce the reported results (20 epochs x 500 batches, no loader workers, which is most
# reliable on macOS). On an Apple M4 each run takes about 25 min; the whole grid is an overnight job.
#   bash run_all.sh data/cornell                 # as reported
#   EPOCHS=40 WORKERS=4 bash run_all.sh data/cornell
set -euo pipefail
ROOT=${1:-data/cornell}
EPOCHS=${EPOCHS:-20}
WORKERS=${WORKERS:-0}
COMMON="--root $ROOT --epochs $EPOCHS --workers $WORKERS"
for fold in 0 1 2 3 4; do
  python train.py $COMMON --split object --fold $fold --modality rgb               --out runs/obj/rgb_f$fold
  python train.py $COMMON --split object --fold $fold --modality rgbd              --out runs/obj/rgbd_f$fold
  python train.py $COMMON --split object --fold $fold --modality rgbd  --mask-aug  --out runs/obj/rgbd_aug_f$fold
  python train.py $COMMON --split object --fold $fold --modality rgbdm --mask-aug  --out runs/obj/rgbdm_aug_f$fold
  python evaluate.py --runs runs/obj/rgb_f$fold runs/obj/rgbd_f$fold runs/obj/rgbd_aug_f$fold runs/obj/rgbdm_aug_f$fold \
                     --csv results/obj_fold$fold.csv --per-image
done
python train.py $COMMON --split image --fold 0 --modality rgbd --out runs/img/rgbd_f0
python evaluate.py --runs runs/img/rgbd_f0 --levels 0 --strategies random --csv results/img_fold0.csv
# optional: transfer-learning detector (ImageNet ResNet-18 encoder) on fold 0
# python train.py $COMMON --split object --fold 0 --arch resnet18 --modality rgbdm --mask-aug --out runs/tl/r18_rgbdm_aug_f0
# (obj_fold?.csv, not obj_fold*.csv: the latter would also match the *_per_image.csv files)
python plot_results.py results/obj_fold?.csv --out results/masking_curves.png
