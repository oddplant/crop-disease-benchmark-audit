#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
audit_protocol.py -- annotation audit protocol for object-detection benchmarks.

Companion implementation of:

  "Annotation Inconsistency Misleads as Long Tail: A Systematic Audit of a
   Multi-Crop Disease Detection Benchmark" (Li, Li & Fang; submitted to
   Plant Pathology).

The protocol performs four audit steps on any YOLO-format detection dataset
(images/ + labels/*.txt, class ids 0..nc-1):

  Step 1  Near-duplicate leakage screen (dHash, 9x8 -> 64-bit, Hamming <= THR)
  Step 2  Degradation-box classification (median box area per class > 0.5)
  Step 3  Threshold sensitivity of Step 2 (THR in 0.3..0.7)
  Step 4  Within-regime Spearman correlations (box area vs per-class AP50,
          training frequency vs per-class AP50)

All steps are pure NumPy/SciPy/Pillow -- no GPU, no training required.

Usage:
  python audit_protocol.py --root /path/to/dataset --nc 30 \
      --ap50 per_class_ap50.json --train train --val valid

  --ap50 JSON: {"names": [...], "ap50_pc": [...], "tail_ids": [...]} (optional;
  Steps 2-3 run without it; Step 4 requires it).
"""
import argparse, collections, csv, hashlib, json, os, glob
import numpy as np
from scipy import stats
from PIL import Image

# --------------------------------------------------------------------- helpers
def dhash(img, size=(9, 8)):
    """Difference hash: 9x8 grayscale -> 64-bit integer."""
    g = img.convert('L').resize(size, Image.LANCZOS)
    px = np.asarray(g, dtype=np.int16)
    diff = (px[:, 1:] > px[:, :-1]).ravel()          # 72 -> keep 8x8=64
    diff = diff[:64]
    bits = ''.join('1' if b else '0' for b in diff)
    return int(bits, 2)


def hamming(a, b):
    return bin(a ^ b).count('1')


# ------------------------------------------------------------------- Step 1
def near_duplicate_screen(root, train_sub, val_sub, thr=5, workers=8):
    """Detect val images with a near-identical twin in train (dHash <= thr)."""
    from concurrent.futures import ThreadPoolExecutor

    def hash_dir(sub):
        out = {}
        for p in glob.glob(os.path.join(root, sub, 'images', '*.*')):
            if not p.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            try:
                with Image.open(p) as im:
                    out[p] = dhash(im)
            except Exception:
                pass
        return out

    tr = hash_dir(train_sub)
    va = hash_dir(val_sub)
    print(f'[Step 1] train hashes: {len(tr)}, val hashes: {len(va)}')

    tr_items = list(tr.items())
    leaked, pairs = [], []
    for vp, vh in va.items():
        best, best_d = None, 10**9
        for tp, th in tr_items:
            d = hamming(vh, th)
            if d < best_d:
                best, best_d = tp, d
        if best_d <= thr:
            leaked.append(vp)
            pairs.append((vp, best, best_d))
    print(f'[Step 1] leaked val images (dHash <= {thr}): '
          f'{len(leaked)}/{len(va)} ({100.0*len(leaked)/max(1,len(va)):.2f}%)')
    with open('near_dup_val_list.txt', 'w') as f:
        f.write('\n'.join(leaked))
    with open('near_dup_val_pairs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['val_path', 'nearest_train', 'hamming'])
        w.writerows(pairs)
    return set(leaked)


# ------------------------------------------------------------- Steps 2 & 3
def class_box_geometry(root, val_sub, nc):
    """Median/mean box area (fraction of image) per class on the val split."""
    areas = collections.defaultdict(list)
    cnt = collections.Counter()
    for f in glob.glob(os.path.join(root, val_sub, 'labels', '*.txt')):
        for ln in open(f):
            p = ln.split()
            if len(p) >= 5:
                c = int(p[0])
                areas[c].append(float(p[3]) * float(p[4]))   # w*h normalized
                cnt[c] += 1
    med = np.array([np.median(areas[c]) if areas[c] else np.nan
                    for c in range(nc)])
    mean = np.array([np.mean(areas[c]) if areas[c] else np.nan
                     for c in range(nc)])
    return med, mean, cnt


def degradation_split(med, thr=0.5):
    degraded = [c for c in range(len(med)) if med[c] > thr]
    normal = [c for c in range(len(med)) if med[c] <= thr]
    return degraded, normal


def threshold_sensitivity(root, val_sub, nc, ap50):
    print('[Step 3] Threshold sensitivity (0.3..0.7):')
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        med, _, _ = class_box_geometry(root, val_sub, nc)
        deg, norm = degradation_split(med, thr)
        d = np.array([ap50[c] for c in deg])
        n = np.array([ap50[c] for c in norm])
        if len(d) >= 2 and len(n) >= 2:
            u, p = stats.mannwhitneyu(d, n, alternative='two-sided')
            # Cliff's delta
            delta = (sum(1 for a in d for b in n if a > b)
                     - sum(1 for a in d for b in n if a < b)) / (len(d) * len(n))
            print(f'  thr={thr:.1f}: deg={len(deg)} norm={len(norm)} '
                  f'| meanAP deg={d.mean():.2f} norm={n.mean():.2f} '
                  f'| MWU p={p:.3e} delta={delta:+.3f}')


# ------------------------------------------------------------------- Step 4
def within_regime_corr(med, cnt, ap50, nc):
    """Spearman: (a) box area vs per-class AP50, (b) frequency vs AP50."""
    for label, inds in (('degraded', [c for c in range(nc) if med[c] > 0.5]),
                        ('normal', [c for c in range(nc) if med[c] <= 0.5])):
        if len(inds) < 3:
            print(f'[Step 4] {label}: too few classes ({len(inds)}), skipped')
            continue
        ap = np.array([ap50[c] for c in inds])
        area = np.array([med[c] for c in inds])
        freq = np.array([cnt[c] for c in inds])
        r1, p1 = stats.spearmanr(area, ap)
        r2, p2 = stats.spearmanr(freq, ap)
        print(f'[Step 4] {label} (n={len(inds)}): '
              f'box-area rho={r1:+.3f} (p={p1:.3f}) | '
              f'freq rho={r2:+.3f} (p={p2:.3f})')


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, help='dataset root')
    ap.add_argument('--nc', type=int, required=True, help='number of classes')
    ap.add_argument('--train', default='train')
    ap.add_argument('--val', default='valid')
    ap.add_argument('--ap50', default=None,
                    help='JSON {"names":[...], "ap50_pc":[...], "tail_ids":[...]}')
    ap.add_argument('--thr', type=int, default=5, help='dHash Hamming threshold')
    args = ap.parse_args()

    # Step 1
    near_duplicate_screen(args.root, args.train, args.val, thr=args.thr)

    # Step 2
    med, mean, cnt = class_box_geometry(args.root, args.val, args.nc)
    deg, norm = degradation_split(med, 0.5)
    print(f'\n[Step 2] Degraded classes (median box area > 0.5): {len(deg)}')
    print('         Normal classes:', len(norm))

    if args.ap50:
        with open(args.ap50) as f:
            R = json.load(f)
        ap50 = np.array(R['ap50_pc'])
        threshold_sensitivity(args.root, args.val, args.nc, ap50)
        within_regime_corr(med, cnt, ap50, args.nc)
    else:
        print('\n[skip] --ap50 not given; Steps 3-4 skipped (AP needed).')


if __name__ == '__main__':
    main()
