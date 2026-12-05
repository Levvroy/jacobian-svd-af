"""Stage 4 analysis: PSNR of GPU renders against the stage-3 ground truth, on exactly the same pixel mask (sigma1 <= 32). Run after quality_eval.py.
Run: python gpu_quality_eval.py nvidia
"""
import os, sys, csv
import numpy as np

tag = sys.argv[1] if len(sys.argv) > 1 else 'nvidia'
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
rows = []
for roll in [0, 15, 30, 45]:
    ref = np.load(os.path.join(root, 'stage3', f'roll{roll}.npz'))
    m = ref['mask']
    row = dict(roll_deg=roll, pixels=int(m.sum()))
    for af in [1, 2, 4, 8, 16]:
        p = os.path.join(root, 'stage4', tag, f'roll{roll}_af{af}.npz')
        if not os.path.exists(p):
            continue
        g = np.load(p)
        assert g['mask'][m].all(), 'GPU ground mask does not cover the evaluation mask'
        mse = np.mean((g['img'][m].astype(np.float64) - ref['gt'][m]) ** 2)
        row[f'psnr_gpu_af{af}'] = f'{10 * np.log10(1 / mse):.2f}'
        if af == 1: # sanity: GPU 1x vs Python isotropic (same pyramid, same LOD rule if spec-like)
            row['psnr_gpu1x_vs_py_iso'] = f'{10 * np.log10(1 / np.mean((g["img"][m] - ref["isotropic"][m]) ** 2)):.2f}'
    rows.append(row); print(row)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'roll_deg', k != 'pixels', k))
os.makedirs(os.path.join(root, 'stage4', tag), exist_ok=True)
with open(os.path.join(root, 'stage4', tag, 'gpu_quality.csv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
