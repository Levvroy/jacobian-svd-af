"""Stage 4b: which tap axis and layout reproduces each GPU's 16x image?

All variants use the LOD rule that matched both GPUs in stage 2,
lam = log2(s1 / min(s1/s2, 16)), N = ceil(min(s1/s2, 16)) taps, and a trilinear
blend with plateau a (0 = plain trilinear, 0.17 = fitted for Intel in blend_analysis.py).
Axis: sigma1*u1 (SVD major axis) or the longer column j_max of J (as in the
specification), either rescaled to length sigma1 or at its own length P_max.
Layout: 'spec' = i/(N+1) - 1/2, 'cell' = (i - 1/2)/N - 1/2.
Run: python tap_axis.py [roll ...] [--tags=nvidia,intel,wgpu_vulkan_intel,...]
     (default all four rolls and tags nvidia,intel; rows are merged into the CSV)
Output: ../results/stage4/tap_axis.csv
"""
import os, sys, csv
import numpy as np
import filters
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
W, H = 640, 360; FOV_Y, PITCH, CAM_H, TEX_SCALE, AF = 60.0, 15.0, 1.0, 512.0, 16
PYR = filters.build_pyramid(filters.checkerboard())

def trilinear(u, v, lam, a):
    lam = np.clip(lam, 0, len(PYR) - 1); l0 = np.floor(lam).astype(np.int64)
    f = np.clip((lam - l0 - a) / (1 - 2 * a), 0, 1); out = np.zeros_like(u)
    for k in np.unique(l0):
        m = l0 == k; k1 = min(k + 1, len(PYR) - 1)
        out[m] = ((1 - f[m]) * filters.bilinear(PYR[k], u[m] / 2**k, v[m] / 2**k) + f[m] * filters.bilinear(PYR[k1], u[m] / 2**k1, v[m] / 2**k1))
    return out

def taps(u, v, axis, n, lam, layout, a):
    acc = np.zeros_like(u)
    for i in range(1, n.max() + 1):
        on = i <= n
        t = i / (n[on] + 1) - 0.5 if layout == 'spec' else (i - 0.5) / n[on] - 0.5
        acc[on] += trilinear(u[on] + t * axis[on, 0], v[on] + t * axis[on, 1], lam[on], a)
    return acc / n

def psnr(a, b): return 10 * np.log10(1 / np.mean((a - b) ** 2))

def main():
    rolls = [int(r) for r in sys.argv[1:] if not r.startswith('--')] or [0, 15, 30, 45]
    tags = next((a.split('=', 1)[1].split(',') for a in sys.argv[1:] if a.startswith('--tags=')), ['nvidia', 'intel'])
    x, y = pixel_grid(W, H)
    path = os.path.join(ROOT, 'stage4', 'tap_axis.csv')
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    for roll in rolls:
        Hm = homography(W, H, FOV_Y, PITCH, roll, CAM_H, TEX_SCALE)
        uv, J, _ = map_and_jacobian(Hm, x, y)
        ref = np.load(os.path.join(ROOT, 'stage3', f'roll{roll}.npz')); m = ref['mask']; gt = ref['gt'][m]
        u, v, Jm = uv[0][m], uv[1][m], J[m]
        gpu = {t: np.load(os.path.join(ROOT, 'stage4', t, f'roll{roll}_af{AF}.npz'))['img'][m].astype(float)
               for t in tags if os.path.exists(os.path.join(ROOT, 'stage4', t, f'roll{roll}_af{AF}.npz'))}
        s1, s2, u1 = svd2x2(Jm); P = np.linalg.norm(Jm, axis=-2)
        rho = np.minimum(s1 / np.maximum(s2, 1e-12), AF); lam = np.log2(np.maximum(s1 / rho, 1e-12))
        n = np.ceil(rho).astype(np.int64)
        col = np.where((P[..., 0] >= P[..., 1])[..., None], Jm[..., :, 0], Jm[..., :, 1])
        axes = {'svd_u1': s1[:, None] * u1, 'jmax_len_s1': col / np.linalg.norm(col, axis=-1, keepdims=True) * s1[:, None], 'jmax_len_pmax': col}
        old = {(r['roll_deg'], r['blend_a'], r['axis'], r['layout']): r for r in rows if int(r['roll_deg']) == roll}
        rows = [r for r in rows if int(r['roll_deg']) != roll]
        for a in (0.0, 0.17):
            for an, ax in axes.items():
                for lay in ('spec', 'cell'):
                    img = taps(u, v, ax, n, lam, lay, a)
                    r = dict(old.get((str(roll), str(a), an, lay), {}))
                    r.update(roll_deg=roll, blend_a=a, axis=an, layout=lay, psnr_vs_gt=f'{psnr(img, gt):.2f}')
                    for t, g in gpu.items():
                        r[f'psnr_vs_{t}16'] = f'{psnr(img, g):.2f}'
                    rows.append(r); print(r)
    keys = ['roll_deg', 'blend_a', 'axis', 'layout', 'psnr_vs_gt'] + sorted({k for r in rows for k in r if k.startswith('psnr_vs_') and k != 'psnr_vs_gt'})
    rows.sort(key=lambda r: (int(r['roll_deg']), float(r['blend_a']), r['axis'], r['layout']))
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)

if __name__ == '__main__':
    main()
