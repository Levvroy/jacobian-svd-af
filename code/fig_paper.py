"""Paper-sized versions of the stage 1 and stage 2 figures (two-column width). Same computations as jacobian_map.py and compare_lod.py, only the layout differs.
Run: python fig_paper.py  -> ../docs/figures/fig_aniso_maps.pdf, fig_lod_residual.pdf
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2
from lod import lod_rules, valid_mask

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'docs', 'figures'); os.makedirs(OUT, exist_ok=True)
meta = json.load(open(os.path.join(ROOT, 'results', 'stage2', 'nvidia', 'meta.json')))
W, H = meta['W'], meta['H']; x, y = pixel_grid(W, H)
ROLLS = [0, 15, 30, 45]
plt.rcParams.update({'font.size': 7})

def scene(roll):
    Hm = homography(W, H, meta['fov_y'], meta['pitch'], roll, meta['cam_h'], meta['tex_scale'])
    _, J, w = map_and_jacobian(Hm, x, y)
    s1, s2, _ = svd2x2(J)
    return J, w, s1, s2

# Fig: anisotropy maps (stage 1)
fig, ax = plt.subplots(3, 4, figsize=(7.0, 2.75), constrained_layout=True)
for k, roll in enumerate(ROLLS):
    J, w, s1, s2 = scene(roll)
    g = (w < 0) & (s1 < 1024)
    P = np.linalg.norm(J, axis=-2); rsp = P.max(-1) / P.min(-1); rsv = s1 / s2
    L = lod_rules(J, s1, s2, 16); lsp, lsv = L['spec'], L['svd']
    mk = lambda a: np.where(g, a, np.nan)
    i0 = ax[0, k].imshow(mk(np.log2(rsv)), vmin=0, vmax=6, cmap='viridis')
    ax[1, k].imshow(mk(np.log2(rsp)), vmin=0, vmax=6, cmap='viridis')
    i2 = ax[2, k].imshow(mk(lsp - lsv), norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=3), cmap='RdBu_r')
    ax[0, k].set_title(f'roll {roll}°')
    for a in ax[:, k]: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel(r'$\log_2\rho$'); ax[1, 0].set_ylabel(r'$\log_2(P_{\max}/P_{\min})$', fontsize=6)
ax[2, 0].set_ylabel(r'$\lambda_{\mathrm{spec}}-\lambda$', fontsize=6)
fig.colorbar(i0, ax=ax[:2, :], shrink=0.8, label=r'$\log_2$ ratio')
fig.colorbar(i2, ax=ax[2, :], shrink=0.9, label='mip levels')
fig.savefig(os.path.join(OUT, 'fig_aniso_maps.pdf'), dpi=200)

# Fig: LOD residual at AF 16 (stage 2, RTX 5050)
fig, ax = plt.subplots(2, 4, figsize=(7.0, 1.95), constrained_layout=True)
for k, roll in enumerate(ROLLS):
    J, w, s1, s2 = scene(roll)
    d = np.load(os.path.join(ROOT, 'results', 'stage2', 'nvidia', f'roll{roll}_af16.npz'))
    m = d['mask'] & valid_mask(w, s1)
    L = lod_rules(J, s1, s2, 16, np.log2(meta['tex_size'])); ls, lc = L['spec'], L['svdc']
    im = ax[0, k].imshow(np.where(m, d['lod'] - ls, np.nan), vmin=-2, vmax=2, cmap='RdBu_r')
    ax[1, k].imshow(np.where(m, d['lod'] - lc, np.nan), vmin=-2, vmax=2, cmap='RdBu_r')
    ax[0, k].set_title(f'roll {roll}°, AF 16x')
    for a in ax[:, k]: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel(r'$\lambda_{\mathrm{gpu}}-\lambda_{\mathrm{spec}}$', fontsize=6)
ax[1, 0].set_ylabel(r'$\lambda_{\mathrm{gpu}}-\lambda_{\mathrm{svd}}$', fontsize=6)
fig.colorbar(im, ax=ax, shrink=0.9, label='mip levels')
fig.savefig(os.path.join(OUT, 'fig_lod_residual.pdf'), dpi=200)
print('saved')
