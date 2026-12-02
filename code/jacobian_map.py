"""Stage 1: per-pixel SVD of the screen-to-texture Jacobian vs the column-norm estimate used by EXT_texture_filter_anisotropic, for several camera roll angles.

Outputs (in ../results/stage1/):
  fig_aniso_maps.png  : rho_svd, rho_spec and LOD difference for each roll angle
  summary.csv         : per-angle statistics over ground pixels
Run: python jacobian_map.py
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2
from lod import lod_rules

W, H_PX = 640, 360
FOV_Y, PITCH, CAM_H, TEX_SCALE = 60.0, 15.0, 1.0, 512.0  # texels per world unit (minification)
ROLLS = [0, 15, 30, 45]
MAX_ANISO = 16
OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'stage1')


def check_jacobian(Hm):
    """Finite-difference check of the analytic Jacobian on a few pixels."""
    x, y = np.array([[200.5, 320.5]]), np.array([[300.5, 340.5]])
    _, J, _ = map_and_jacobian(Hm, x, y)
    h = 1e-3
    uvx1, _, _ = map_and_jacobian(Hm, x + h, y); uvx0, _, _ = map_and_jacobian(Hm, x - h, y)
    uvy1, _, _ = map_and_jacobian(Hm, x, y + h); uvy0, _, _ = map_and_jacobian(Hm, x, y - h)
    Jfd = np.stack([(uvx1 - uvx0) / (2 * h), (uvy1 - uvy0) / (2 * h)], axis=-1)
    Jfd = np.moveaxis(Jfd, 0, -2)
    return np.abs(J - Jfd).max() / np.abs(J).max()

def main():
    os.makedirs(OUT, exist_ok=True)
    x, y = pixel_grid(W, H_PX)
    fig, axes = plt.subplots(3, len(ROLLS), figsize=(4 * len(ROLLS), 7.2), constrained_layout=True)
    rows = []
    for k, roll in enumerate(ROLLS):
        Hm = homography(W, H_PX, FOV_Y, PITCH, roll, CAM_H, TEX_SCALE)
        _, J, w = map_and_jacobian(Hm, x, y)
        ground = w < 0          # ray goes downward (dz < 0) and hits z = 0
        # far pixels near the horizon have huge footprints; keep a usable band
        s1, s2, _ = svd2x2(J)
        ground &= s1 < 1024
        P = np.linalg.norm(J, axis=-2)
        rho_spec = P.max(-1) / np.maximum(P.min(-1), 1e-12)
        rho_svd = s1 / np.maximum(s2, 1e-12)
        L = lod_rules(J, s1, s2, MAX_ANISO)
        dlam = L['spec'] - L['svd']      # same rule (with ceil), column norms vs singular values
        mask = lambda a: np.where(ground, a, np.nan)

        im0 = axes[0, k].imshow(mask(np.log2(rho_svd)), vmin=0, vmax=6, cmap='viridis')
        im1 = axes[1, k].imshow(mask(np.log2(rho_spec)), vmin=0, vmax=6, cmap='viridis')
        im2 = axes[2, k].imshow(mask(dlam), vmin=0, vmax=3, cmap='magma')
        axes[0, k].set_title(f'roll = {roll}°')
        for a in axes[:, k]:
            a.set_xticks([]); a.set_yticks([])

        g = dlam[ground]
        rows.append(dict(roll_deg=roll, ground_pixels=int(ground.sum()),
                         jacobian_fd_relerr=f'{check_jacobian(Hm):.2e}',
                         median_rho_svd=f'{np.median(rho_svd[ground]):.2f}',
                         median_rho_spec=f'{np.median(rho_spec[ground]):.2f}',
                         median_dlod=f'{np.median(g):.3f}',
                         max_dlod=f'{g.max():.3f}',
                         pct_dlod_gt_0_5=f'{100 * np.mean(g > 0.5):.1f}'))
    axes[0, 0].set_ylabel(r'$\log_2(\sigma_1/\sigma_2)$')
    axes[1, 0].set_ylabel(r'$\log_2(P_{max}/P_{min})$')
    axes[2, 0].set_ylabel(r'$\lambda_{spec}-\lambda_{svd}$')
    fig.colorbar(im0, ax=axes[0, :], shrink=0.8); fig.colorbar(im1, ax=axes[1, :], shrink=0.8)
    fig.colorbar(im2, ax=axes[2, :], shrink=0.8, label='mip levels')
    fig.savefig(os.path.join(OUT, 'fig_aniso_maps.png'), dpi=150)
    with open(os.path.join(OUT, 'summary.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
    for r in rows:
        print(r)

if __name__ == '__main__':
    main()
