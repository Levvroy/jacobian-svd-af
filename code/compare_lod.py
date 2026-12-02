"""Stage 2 analysis: which LOD rule does the GPU follow?

Compares the measured LOD against the two predictions from analytic J:
  spec : lambda = log2(Pmax / N),  N = min(ceil(Pmax/Pmin), af)   (column norms)
  svd  : lambda = log2(s1 / N),    N = min(ceil(s1/s2), af)       (singular values)
  svdc : lambda = log2(s1 / N),    N = min(s1/s2, af), no ceil    (= max(log2 s2, log2(s1/af)))
Both clamped to [0, max_level]. Also checks J_gpu (dFdx/dFdy) against analytic J.
Run: python compare_lod.py nvidia   (folder name under results/stage2/)
"""
import os, sys, json, csv
import numpy as np
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2
from lod import lod_rules, valid_mask

tag = sys.argv[1] if len(sys.argv) > 1 else 'nvidia'
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'stage2', tag)
meta = json.load(open(os.path.join(base, 'meta.json')))
W, H_PX = meta['W'], meta['H']
max_level = np.log2(meta['tex_size'])
x, y = pixel_grid(W, H_PX)

rows, panels = [], []
for f in sorted(os.listdir(base)):
    if not f.endswith('.npz'):
        continue
    roll, af = (int(s) for s in f[4:-4].split('_af'))
    d = np.load(os.path.join(base, f))
    Hm = homography(W, H_PX, meta['fov_y'], meta['pitch'], roll, meta['cam_h'], meta['tex_scale'])
    _, J, w = map_and_jacobian(Hm, x, y)
    s1, s2, _ = svd2x2(J)
    m = d['mask'] & valid_mask(w, s1)
    lam_gpu = d['lod']
    L = lod_rules(J, s1, s2, af, max_level)
    lam_spec, lam_svd, lam_svdc = L['spec'], L['svd'], L['svdc']
    e_spec, e_svd = np.abs(lam_gpu - lam_spec)[m], np.abs(lam_gpu - lam_svd)[m]
    e_svdc = np.abs(lam_gpu - lam_svdc)[m]
    jerr = np.linalg.norm(d['J_gpu'] - J, axis=(-2, -1))[m] / np.linalg.norm(J, axis=(-2, -1))[m]
    rows.append(dict(roll_deg=roll, af=af, pixels=int(m.sum()),
                     median_abs_err_spec=f'{np.median(e_spec):.3f}',
                     median_abs_err_svd=f'{np.median(e_svd):.3f}',
                     median_abs_err_svdc=f'{np.median(e_svdc):.3f}',
                     p95_abs_err_spec=f'{np.percentile(e_spec, 95):.3f}',
                     p95_abs_err_svd=f'{np.percentile(e_svd, 95):.3f}',
                     p95_abs_err_svdc=f'{np.percentile(e_svdc, 95):.3f}',
                     median_J_relerr=f'{np.median(jerr):.3e}'))
    if af == 16:
        panels.append((roll, np.where(m, lam_gpu - lam_spec, np.nan), np.where(m, lam_gpu - lam_svdc, np.nan)))

rows.sort(key=lambda r: (r['roll_deg'], r['af']))
with open(os.path.join(base, 'lod_comparison.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
for r in rows:
    print(r)

try: # matplotlib DLLs may be blocked by Windows Smart App Control; the CSV is still written
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError as e:
    print('matplotlib unavailable, skipping figure:', e); panels = []

if panels:
    panels.sort()
    fig, ax = plt.subplots(2, len(panels), figsize=(4 * len(panels), 5), constrained_layout=True)
    ax = np.atleast_2d(ax).reshape(2, -1)
    for k, (roll, a, b) in enumerate(panels):
        im = ax[0, k].imshow(a, vmin=-2, vmax=2, cmap='RdBu_r')
        ax[1, k].imshow(b, vmin=-2, vmax=2, cmap='RdBu_r')
        ax[0, k].set_title(f'roll = {roll}°, AF 16x')
        for q in ax[:, k]:
            q.set_xticks([]); q.set_yticks([])
    ax[0, 0].set_ylabel(r'$\lambda_{gpu}-\lambda_{spec}$')
    ax[1, 0].set_ylabel(r'$\lambda_{gpu}-\lambda_{svd}$ (no ceil)')
    fig.colorbar(im, ax=ax, shrink=0.8, label='mip levels')
    fig.savefig(os.path.join(base, 'fig_lod_residual.png'), dpi=150)
