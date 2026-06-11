# Face & Mask Classifier

A lightweight dual-head classifier that detects **faces vs non-faces** and **masked vs unmasked faces** by attaching two small PyTorch heads on top of a frozen MobileFaceNet ONNX backbone (InsightFace `w600k_mbf.onnx`).

---

## How it works

```
112×112 BGR crop
       │
       ▼
MobileFaceNet ONNX (frozen)   ← w600k_mbf.onnx
       │
  512-d embedding
       │
   ┌───┴───┐
   ▼       ▼
face_head  mask_head
(2 classes) (2 classes)

face:  0 = non-face   1 = face
mask:  0 = no-mask    1 = mask
```

Only the two heads are trained — the backbone is never modified. This keeps training fast and the final model small.

---

## Requirements

- Python 3.9+
- CUDA-capable GPU (recommended for training; inference runs on CPU)
- InsightFace `buffalo_s` model pack at `~/.insightface/models/buffalo_s/w600k_mbf.onnx`

### Install dependencies

```bash
# Create and activate the included virtual environment
classifierenv\Scripts\activate       # Windows
# source classifierenv/bin/activate  # Linux / macOS

pip install -r requirements.txt
```

Key packages: `torch`, `onnxruntime-gpu`, `onnx`, `opencv-python`, `insightface`, `scikit-learn`, `tqdm`

---

## Data layout

All images must be **112×112 BGR crops** produced by RetinaFace `norm_crop()`.

```
data/
├── train/
│   ├── face/        # face crops (face_label=1, mask_label=-1)
│   ├── non-face/    # partial / non-face crops (face_label=0, mask_label=-1)
│   ├── mask/        # masked face crops (face_label=1, mask_label=1)
│   └── non-mask/    # unmasked face crops (face_label=1, mask_label=0)
└── val/
    └── ...same structure...
```

`non-face` samples receive `mask_label = -1` — the mask head receives zero gradient from them.

---

## Training

Training is split into two independent phases so each head can be developed separately.

### Phase 1 — Face / Non-Face head

```bash
python train.py \
    --onnx_path ~/.insightface/models/buffalo_s/w600k_mbf.onnx \
    --data_root data/ \
    --save_dir  checkpoints/phase1 \
    --mask_weight 0.0 \
    --epochs 50 \
    --patience 7
```

Saves `checkpoints/phase1/best_face_head.pt` on best validation **Recall**.

### Phase 2 — Mask / No-Mask head

```bash
python train.py \
    --onnx_path   ~/.insightface/models/buffalo_s/w600k_mbf.onnx \
    --data_root   data/ \
    --save_dir    checkpoints/phase2 \
    --face_weight 0.0 \
    --mask_weight 1.0 \
    --resume      checkpoints/phase1/best_face_head.pt \
    --lr          1e-4 \
    --epochs      50 \
    --patience    7
```

Saves `checkpoints/phase2/best_mask_head.pt` on best validation **Accuracy**.

### Training outputs (inside `--save_dir`)

| File | Contents |
|---|---|
| `train.log` | Full console output persisted to disk |
| `metrics.csv` | One row per epoch — easy to open in Excel / pandas |
| `metrics.jsonl` | Same as CSV but includes confusion matrices |
| `best_face_head.pt` | Best face head checkpoint |
| `best_mask_head.pt` | Best mask head checkpoint |

### Key training arguments

| Argument | Default | Description |
|---|---|---|
| `--epochs` | 50 | Max training epochs |
| `--patience` | 7 | Early stopping patience (0 = disabled) |
| `--batch_size` | 256 | Batch size |
| `--lr` | 1e-3 | Learning rate |
| `--face_weight` | 1.0 | Weight for face head loss |
| `--mask_weight` | 1.0 | Weight for mask head loss |
| `--num_workers` | 4 | DataLoader workers |
| `--resume` | None | Path to checkpoint to resume from |

---

## Export pipeline

### Step 1 — Export heads to ONNX

```bash
python export_infer.py --mode export \
    --onnx_path "~/.insightface/models/buffalo_s/w600k_mbf.onnx" \
    --face_ckpt checkpoints/phase1/best_face_head.pt \
    --mask_ckpt checkpoints/phase2/best_mask_head.pt \
    --output    classifier_heads.onnx
```

### Step 2 — Merge backbone + heads into a single ONNX

```bash
python merge.py \
    --backbone w600k_mbf.onnx \
    --heads    classifier_heads.onnx \
    --output   classifier_full.onnx \
    --verify \
    --benchmark
```

`--verify` numerically validates that the fused model produces identical outputs to the chained model.  
`--benchmark` compares chained vs fused latency.

### Step 3 (optional) — Prune channels

Removes low-importance channels directly from the ONNX graph (no PyTorch needed). Handles Conv→BN→PReLU chains and depthwise separable convolutions.

```bash
python onnx_prune.py \
    --input  classifier_full.onnx \
    --output classifier_full_pruned.onnx \
    --amount 0.3          # fraction of channels to remove (0.0–1.0)
```

### Step 4 (optional) — Quantize to INT8

```bash
# Dynamic quantization (no calibration data needed)
python quantize.py --mode dynamic \
    --input  classifier_full.onnx \
    --output classifier_full_int8.onnx

# Static quantization (better accuracy, needs calibration images)
python quantize.py --mode static \
    --input    classifier_full.onnx \
    --output   classifier_full_int8.onnx \
    --cal_dir  data/val/face \
    --cal_size 200
```

### Step 5 — Save ORT-optimized graph (run once)

```bash
python export_infer.py --mode optimize \
    --fused_onnx classifier_full.onnx \
    --output     classifier_full_opt.onnx
```

---

## Benchmarking

Target: **P95 latency ≤ 5 ms** per image.

```bash
# Fused model
python export_infer.py --mode benchmark \
    --fused_onnx classifier_full.onnx \
    --img_dir    data/val/face \
    --runs       200

# Chained (two separate ONNX files)
python export_infer.py --mode benchmark \
    --onnx_path  "~/.insightface/models/buffalo_s/w600k_mbf.onnx" \
    --heads_onnx classifier_heads.onnx \
    --img_dir    data/val/face \
    --runs       200
```

---

## Threshold analysis

Evaluates both heads across 11 confidence thresholds (0.10 – 0.99) and saves CSVs.

```bash
python threshold_analysis.py \
    --onnx_path  "~/.insightface/models/buffalo_s/w600k_mbf.onnx" \
    --heads_onnx classifier_heads.onnx \
    --img_dir    data/val \
    --output_dir reports/
```

Output files in `reports/`:

| File | Contents |
|---|---|
| `face_threshold_analysis.csv` | Overall face head metrics per threshold |
| `face_per_class_threshold.csv` | TP / FN per folder per threshold (face head) |
| `mask_threshold_analysis.csv` | Overall mask head metrics per threshold |
| `mask_per_class_threshold.csv` | TP / FN per folder per threshold (mask head) |

---

## File reference

| File | Purpose |
|---|---|
| `model.py` | `MobileFaceNetONNX` backbone wrapper + `DualHeadClassifier` |
| `dataset.py` | `FaceMaskDataset` + `build_dataloaders` |
| `train.py` | Training loop, logging, early stopping |
| `export_infer.py` | Export heads to ONNX, optimize graph, benchmark |
| `merge.py` | Merge backbone + heads into single ONNX |
| `onnx_prune.py` | Direct ONNX channel pruning |
| `quantize.py` | Dynamic / static INT8 quantization |
| `threshold_analysis.py` | Per-threshold metric evaluation |
| `cutout.py` | Data prep utility — edge-crop non-face samples |
