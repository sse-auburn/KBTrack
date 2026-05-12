# KBTrack

**Cloud-Enabled Temporal Identity Inference for Accurate Counting in Ornamental Plant Inventory Management**

KBTrack is a multi-object tracking and counting framework for ornamental nurseries. It combines an ensemble of two YOLOv11x-seg variants with a temporal identity inference module built on ByteTrack to count plants accurately under dense canopies and prolonged occlusion.

---

## Project structure

```
KBTrack/
├── create_cutmix_dataset.py   # CLI: build the CutMix-augmented dataset
├── train_eval_ensemble.py     # CLI: train, evaluate, and infer with the ensemble
└── kbtrack/
    ├── utils.py               # set_seed
    ├── cutmix/
    │   ├── geometry.py        # cut-region sampling, bbox/polygon clipping
    │   ├── labels.py          # YOLO label I/O
    │   ├── augment.py         # cutmix_pair (core augmentation)
    │   └── builder.py         # build_cutmix_dataset
    └── ensemble/
        ├── hooks.py           # FeatureIntertwineHook
        ├── fusion.py          # softmax-weighted ensemble fusion
        ├── train.py           # train_cutmix_model, train_transfer_model
        └── evaluate.py        # evaluate_ensemble, run_inference
```

---

## Requirements

```
torch >= 2.0
ultralytics >= 8.3        # YOLOv11 support
opencv-python
numpy
pyyaml
```

Install:

```bash
pip install torch torchvision ultralytics opencv-python numpy pyyaml
```

---

## Data layout (YOLO format)

Both detection and instance-segmentation labels are supported.

```
dataset/
├── images/
│   ├── train/   *.jpg / *.png
│   ├── val/
│   └── test/
├── labels/
│   ├── train/   *.txt  (one instance per line: class cx cy w h [x1 y1 x2 y2 ...])
│   ├── val/
│   └── test/
└── data.yaml
```

`data.yaml` example:

```yaml
path: /path/to/dataset
train: images/train
val:   images/val
test:  images/test
nc: 2
names: [Azalea, Ligustrum_Sunshine]
```

---

## Step 1 — Build the CutMix dataset

CutMix randomly overlays a rectangular patch from one image onto another and blends labels proportionally (Eq. 1 of the paper):

```
x̃ = M ⊙ x_A + (1 − M) ⊙ x_B
λ = |M| / |x|
```

```bash
python create_cutmix_dataset.py \
    --src-images dataset/images/train \
    --src-labels dataset/labels/train \
    --out-dir    cutmix_dataset \
    --n-augmented 500 \
    --alpha 1.0 \
    --copy-originals
```

| Argument | Default | Description |
|---|---|---|
| `--src-images` | — | Source training images directory |
| `--src-labels` | — | Corresponding YOLO label directory |
| `--out-dir` | `cutmix_dataset` | Output root |
| `--split` | `train` | Sub-folder name inside `images/` and `labels/` |
| `--n-augmented` | `500` | Number of CutMix pairs to generate |
| `--alpha` | `1.0` | Beta distribution concentration for λ sampling |
| `--copy-originals` | off | Also copy source images/labels to output |
| `--seed` | `42` | Random seed |

Create a `data.yaml` for the CutMix output dataset pointing to `cutmix_dataset/` before training.

---

## Step 2 — Train the ensemble models

### Model 1: CutMix-augmented YOLOv11x-seg

```bash
python train_eval_ensemble.py train-cutmix \
    --data    cutmix_dataset/data.yaml \
    --epochs  200 \
    --imgsz   640 \
    --batch   16 \
    --device  0,1 \
    --project runs/cutmix \
    --name    yolov11x_cutmix
```

### Model 2: Cross-species sequential transfer learning

Three automatic stages:

| Stage | What happens |
|---|---|
| **2a** | YOLOv11x-seg trained on Ligustrum 'Sunshine' from COCO weights (learns dense-canopy representations) |
| **2b** | Early layers frozen; fine-tuned on Azalea (adapts to sparse structure) |
| **2c** | Feature intertwining: α ~ U(0.3, 0.7) blends intermediate feature maps from both species (Eq. 2) |

```bash
python train_eval_ensemble.py train-transfer \
    --ligustrum-data lig/data.yaml \
    --azalea-data    az/data.yaml \
    --epochs         200 \
    --imgsz          640 \
    --batch          16 \
    --freeze-layers  10 \
    --device         0,1 \
    --project        runs/transfer \
    --name           yolov11x_transfer
```

Trained weights are saved under:
- `runs/cutmix/yolov11x_cutmix/weights/best.pt`
- `runs/transfer/yolov11x_transfer_stage3_intertwine/weights/best.pt`

---

## Step 3 — Evaluate the ensemble

The ensemble fuses predictions via softmax-weighted combination (Eqs. 3–4):

```
p_i^m  = softmax(z_i^m)
p̂_i   = β · p_i^(cutmix) + (1 − β) · p_i^(transfer)
```

```bash
python train_eval_ensemble.py evaluate \
    --cutmix-weights   runs/cutmix/yolov11x_cutmix/weights/best.pt \
    --transfer-weights runs/transfer/yolov11x_transfer_stage3_intertwine/weights/best.pt \
    --data   dataset/data.yaml \
    --beta   0.5 \
    --imgsz  640 \
    --conf   0.25 \
    --iou    0.45 \
    --device 0
```

Reports per-model Precision / Recall / mAP@50 / mAP@50-95 (detection + segmentation) and per-class ensemble detection counts on the test split.

---

## Step 4 — Inference

```bash
python train_eval_ensemble.py infer \
    --cutmix-weights   runs/cutmix/yolov11x_cutmix/weights/best.pt \
    --transfer-weights runs/transfer/yolov11x_transfer_stage3_intertwine/weights/best.pt \
    --source  path/to/images_or_video \
    --beta    0.5 \
    --conf    0.25 \
    --iou     0.45 \
    --device  0 \
    --out-dir ensemble_results
```

Annotated output images are written to `ensemble_results/`.

---

## Results (from the paper)

| Model | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| YOLOv11x-seg (baseline) | 0.829 | 0.791 | 0.883 | 0.698 |
| **Ensemble (ours)** | **0.932** | **0.952** | **0.982** | **0.792** |

Counting accuracy on 35 test beds: **0.988** (RMSE 0.669).  
Identity switches reduced by **53%** over worst-case baseline.

---

## Citation

```
Rafi, M. H., Syed, H. H., Ahmad, F., Pickens, J., & Rehman, T. U.
KBTrack: Cloud-Enabled Temporal Identity Inference for Accurate Counting
in Ornamental Plant Inventory Management.
```
