# Dataset: Cornell Grasp Dataset

* **Original source:** Jiang, Moseson & Saxena (2011), Cornell Personal Robotics Lab (the original page is offline).
* **Mirror used in this project:** <https://www.kaggle.com/datasets/oneoneliu/cornell-grasp>
* **Content:** 885 RGB-D images (640 × 480) of 244 physical objects from 93 categories according to `z.txt`
  (the original paper rounds this to "240 objects"), each lying alone on a white table;
  hand-labelled grasp rectangles: 5,110 positive (good) and 2,909 negative (bad) in the original release.
* **Files per image** (`XXXX` = image number):
  * `pcdXXXXr.png`: RGB image
  * `pcdXXXX.txt` (point cloud) or `pcdXXXXd.tiff` (depth image): depth
  * `pcdXXXXcpos.txt` / `pcdXXXXcneg.txt`: positive / negative grasp rectangles, 4 corner points (x y) per rectangle
* **`z.txt` (in this folder):** maps every image to its physical object and category
  (`<image> <object id> <category> <background>`). It is needed for the object-wise (unseen-object) split.
  It shipped with the original release but is missing from the Kaggle mirror; this copy comes from the
  original `processedData` files.

## Setup

Download the Kaggle dataset and unzip it so that the numbered folders are inside `data/cornell/`:

```
data/cornell/01/pcd0100r.png
data/cornell/01/pcd0100cpos.txt
...
data/cornell/10/...
```

The loader searches sub-folders recursively, so other layouts work too. `z.txt` is found automatically:
first under `data/cornell/`, then from the environment variable `GRASP15_ZTXT`, and otherwise this folder's copy is used. The dataset itself is **not** redistributed in this repository.
