# crop-disease-benchmark-audit

Annotation audit protocol for object-detection benchmarks in agriculture.

Companion code for:

> **Annotation Inconsistency Misleads as Long Tail: A Systematic Audit of a
> Multi-Crop Disease Detection Benchmark**
> Kun Li, Na Li, Junfei Fang. *Plant Pathology* (submitted).

## What this does

The Mendeley Multi-Crop Disease Dataset (Kumar 2025, CC BY 4.0; 21,875 images,
42,667 boxes, 30 classes across 5 crops) is widely used as a crop-disease
object-detection benchmark. A systematic audit reveals that **15 of 30 classes
carry near-whole-image bounding boxes** (median box area > 50% of the image),
which reduces detection to image classification and makes cross-class accuracy
comparison invalid. Both the "long-tail" and the "small-object" framings of
this benchmark are artifacts of that annotation inconsistency.

This repository contains the audit protocol implementation used to reach that
conclusion. It is fully scriptable, runs on CPU, and can be applied to any
YOLO-format detection dataset before it is used as an evaluation benchmark.

## Steps

| Step | What it checks | How |
|---|---|---|
| 1 | Near-duplicate leakage across splits | dHash (9x8, 64-bit) + Hamming <= 5 |
| 2 | Degradation-box classification | per-class median box area > 0.5 |
| 3 | Threshold sensitivity | repeat Step 2 for 0.3..0.7 |
| 4 | Within-regime correlation | Spearman: box area & frequency vs per-class AP50 |

## Usage

```bash
pip install numpy scipy pillow

python audit_protocol.py \
  --root /path/to/dataset \
  --nc 30 \
  --train train --val valid \
  --ap50 per_class_ap50.json
```

`per_class_ap50.json` (optional, needed for Steps 3–4):
```json
{"names": ["class_a", ...], "ap50_pc": [83.9, ...], "tail_ids": [3, 7, ...]}
```

Outputs: `near_dup_val_list.txt` (leaked images), `near_dup_val_pairs.csv`
(audit trail), and console reports for Steps 2–4.

## Key numbers reproduced

With the Mendeley Multi-Crop Disease Dataset and a YOLOv8n baseline trained
under strict zero augmentation (C0):

- 536 / 4,374 validation images (12.25%) are near-duplicates of train images.
- Degraded classes (15/30) average **86.33** AP50 vs **46.78** for normal
  classes (Mann–Whitney U p = 1.40e-3, Cliff's delta = +0.689), a 39.55-point
  gap robust across thresholds 0.3–0.7.
- Within each regime, neither box area nor training frequency explains
  per-class AP50 (Spearman |rho| < 0.25, p > 0.38).
- The 8 nominal tail classes split along the annotation boundary: degraded
  tails average 91.31 vs 13.93 for normal tails (77.38-point gap, zero overlap).
- Cross-architecture ranking stability (RT-DETR-L, YOLOv9t): Spearman
  rho = 0.96–0.99 vs the YOLOv8n ranking, confirming the dual-regime pattern is
  a dataset property, not a model artifact.

## License

Code: MIT. Dataset: CC BY 4.0 (see Kumar 2025). Citation to the paper
appreciated.
