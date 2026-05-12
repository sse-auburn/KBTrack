# KBTrack

**Cloud-Enabled Temporal Identity Inference for Accurate Counting in Ornamental Plant Inventory Management**

KBTrack is a multi-object tracking and counting framework for ornamental nurseries. It combines an ensemble of two YOLOv11x-seg variants with a temporal identity inference module built on ByteTrack to count plants accurately under dense canopies and prolonged occlusion.

---

## Project structure

```
KBTrack/
├── create_cutmix_dataset.py   # CLI: build the CutMix-augmented dataset
├── train_eval_ensemble.py     # CLI: train, evaluate, and infer with the ensemble
├── run_tracker.py             # CLI: run KBTrack on video / image directory
└── kbtrack/
    ├── utils.py               # set_seed
    ├── cutmix/
    │   ├── geometry.py        # cut-region sampling, bbox/polygon clipping
    │   ├── labels.py          # YOLO label I/O
    │   ├── augment.py         # cutmix_pair (core augmentation)
    │   └── builder.py         # build_cutmix_dataset
    ├── ensemble/
    │   ├── hooks.py           # FeatureIntertwineHook
    │   ├── fusion.py          # softmax-weighted ensemble fusion
    │   ├── train.py           # train_cutmix_model, train_transfer_model
    │   └── evaluate.py        # evaluate_ensemble, run_inference
    └── tracker/
        ├── kalman.py          # constant-velocity Kalman filter
        ├── track.py           # Detection, Track, TrackState
        ├── matching.py        # IoU, cost matrix (Eq. 9), Hungarian matching
        ├── bytetrack.py       # two-stage short-term association (Algorithm 1)
        ├── idsdm.py           # Identity Switch Detection Module (Algorithm 2)
        ├── odm.py             # Occlusion Detection Module (Algorithm 3)
        └── kbtracker.py       # KBTracker: orchestrates all three modules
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

---

## Step 5 — Run the tracker

```bash
# Ensemble mode (recommended)
python run_tracker.py \
    --cutmix-weights   runs/cutmix/yolov11x_cutmix/weights/best.pt \
    --transfer-weights runs/transfer/yolov11x_transfer_stage3_intertwine/weights/best.pt \
    --source  path/to/video.mp4 \
    --beta    0.5 \
    --out-dir tracker_output

# Single model mode
python run_tracker.py \
    --weights runs/cutmix/yolov11x_cutmix/weights/best.pt \
    --source  path/to/video.mp4 \
    --out-dir tracker_output
```

### Tracker architecture

| Module | Algorithm | Responsibility |
|---|---|---|
| **ByteTracker** | Alg. 1 | Kalman + two-stage Hungarian association per frame |
| **IDSDM** | Alg. 2 | Rolling queue of n frames; detects & corrects identity switches |
| **ODM** | Alg. 3 | Flags merged-mask detections; splits trajectories when occlusion resolves |
| **KBTracker** | — | Orchestrates all three; maintains unique-ID count |

### Key tracker parameters

| Flag | Default | Description |
|---|---|---|
| `--tau-high` | 0.6 | High-confidence detection threshold (τ_h) |
| `--tau-low` | 0.1 | Low-confidence detection threshold (τ_l) |
| `--gate-high` | 0.7 | Max cost for stage-1 match (1 - IoU + penalty) |
| `--gate-low` | 1.0 | Max cost for stage-2 match |
| `--label-penalty` | 0.5 | Extra cost for class mismatch (λ in Eq. 9) |
| `--max-lost-age` | 30 | Frames a lost track is retained before deletion |
| `--min-hits` | 3 | Detections needed to confirm a track |
| `--queue-len` | 60 | Maximum IDSDM frame queue length (n) |
| `--theta-ratio` | 0.5 | Fraction of queue = "standard" appearances (θ = ratio × n) |
| `--alpha` | 0.3 | Temporal region proportion for IDSDM lost/new classification |
| `--odm-beta` | 2.0 | Area anomaly threshold: flag if area > μ + β·σ |
| `--odm-delta` | 10 | Search window (frames) after a merged track terminates |

### Outputs

```
tracker_output/
├── tracked.mp4      # annotated video with bounding boxes, masks, and IDs
└── tracks.csv       # frame, track_id, class, cx, cy, w, h, state
```

The final plant count is printed at the end and equals the number of **unique confirmed track IDs** seen across the entire video (ID-based counting, Section 3.3).

---

---

## Step 6 — Evaluate tracking results

`run_tracker.py` writes two files to `--out-dir`:
- `tracks.csv` — per-frame confirmed detections
- `corrections.json` — IDSDM correction log (needed for CIDP)

Ground truth must be in standard **MOT format** (one `.txt` per sequence, produced by DarkLabel):
```
frame, id, left, top, width, height, confidence, class, visibility
```

### Single sequence

```bash
python eval_tracker.py single \
    --gt-file     annotations/seq1_gt.txt \
    --pred-csv    tracker_output/seq1/tracks.csv \
    --corrections tracker_output/seq1/corrections.json \
    --gt-count    47 \
    --iou-thresh  0.5 \
    --out         results/seq1_metrics.csv
```

### Batch (all sequences)

```bash
python eval_tracker.py batch \
    --gt-dir   annotations/ \
    --pred-dir tracker_output/ \
    --counts   counts.csv \
    --out      results/all_metrics.csv
```

`counts.csv` maps each sequence name to its ground-truth plant count:
```
seq1, 47
seq2, 32
```

### Metrics explained

| Metric | Formula | Description |
|---|---|---|
| **MOTA** | 1 − (FP+FN+IDSW) / GT | Overall tracking accuracy |
| **MOTP** | mean IoU of matched pairs | Localisation precision |
| **IDSW** | count | Identity switches |
| **Frag** | count | Trajectory fragmentations |
| **HOTA** | √(DetA × AssA), mean over α∈[0.05,0.95] | Balanced detection + association |
| **CIDP** | TP corrections / all corrections (Eq. 13) | Quality of IDSDM corrections |
| **MAE** | mean \|pred − gt\| | Counting error |
| **RMSE** | √mean(pred − gt)² | Counting error (penalises outliers) |

---

## Citation

```
Rafi, M. H., Syed, H. H., Ahmad, F., Pickens, J., & Rehman, T. U.
KBTrack: Cloud-Enabled Temporal Identity Inference for Accurate Counting
in Ornamental Plant Inventory Management.
```
