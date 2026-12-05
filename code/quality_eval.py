"""Stage 3: image quality of isotropic / spec-AF / SVD-AF against a supersampled ground truth, on the same scene as stages 1-2 (checkerboard texture).

Ground truth: S x S jittered-free box supersampling of level 0 per pixel, using the exact homography. It is only trusted where sample spacing <= 1 texel, i.e. sigma1 <= S, so PSNR is reported on that mask only.
Outputs: ../results/stage3/roll{r}.npz (images), quality.csv
Run: python quality_eval.py [roll ...]      (default: 0 15 30 45)
"""
import os, sys, csv
import numpy as np
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2
from filters import checkerboard, build_pyramid, bilinear, isotropic, spec_af, svd_af, svd_af_ceil

W, H_PX = 640, 360
FOV_Y, PITCH, CAM_H, TEX_SCALE = 60.0, 15.0, 1.0, 512.0 # same as stages 1-2
S = 32 # supersamples per axis
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'stage3')

def ground_truth(Hm, px, py, chunk=4000):
    """Box filter over each pixel: mean of S*S bilinear samples of level 0."""
    tex0 = PYR[0]
    off = (np.arange(S) + 0.5) / S - 0.5
    ox, oy = [a.ravel() for a in np.meshgrid(off, off)]
    out = np.empty(px.size)
    for a in range(0, px.size, chunk):
        X = px[a:a + chunk, None] + ox; Y = py[a:a + chunk, None] + oy
        p = np.einsum('ij,jnk->ink', Hm, np.stack([X, Y, np.ones_like(X)]))
        out[a:a + chunk] = bilinear(tex0, p[0] / p[2], p[1] / p[2]).mean(1)
    return out

def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2)) # peak = 1 (texture in [0,1])

PYR = build_pyramid(checkerboard())

def main():
    rolls = [int(a) for a in sys.argv[1:]] or [0, 15, 30, 45]
    os.makedirs(OUT, exist_ok=True)
    x, y = pixel_grid(W, H_PX)
    csv_path = os.path.join(OUT, 'quality.csv')
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) and os.path.getsize(csv_path) else []
    rows = [r for r in rows if 'psnr_svd_af_ceil' in r] # drop rows from older versions
    for roll in rolls:
        Hm = homography(W, H_PX, FOV_Y, PITCH, roll, CAM_H, TEX_SCALE)
        uv, J, w = map_and_jacobian(Hm, x, y)
        s1, s2, _ = svd2x2(J)
        m = (w < 0) & (s1 <= S)
        u, v, Jm = uv[0][m], uv[1][m], J[m]
        imgs = {'gt': ground_truth(Hm, x[m], y[m]),
                'isotropic': isotropic(PYR, u, v, Jm),
                'spec_af': spec_af(PYR, u, v, Jm),
                'svd_af_ceil': svd_af_ceil(PYR, u, v, Jm),
                'svd_af': svd_af(PYR, u, v, Jm)}
        full = {k: np.where(m, 0.0, np.nan) for k in imgs}
        for k in imgs:
            full[k][m] = imgs[k]
        np.savez_compressed(os.path.join(OUT, f'roll{roll}.npz'), mask=m, **full)
        rows = [r for r in rows if int(r['roll_deg']) != roll]
        rows.append(dict(roll_deg=roll, pixels=int(m.sum()), S=S, median_rho=f'{np.median((s1 / s2)[m]):.2f}', **{f'psnr_{k}': f'{psnr(imgs[k], imgs["gt"]):.2f}' for k in ['isotropic', 'spec_af', 'svd_af_ceil', 'svd_af']}))
        print(rows[-1])
    rows.sort(key=lambda r: int(r['roll_deg']))
    with open(csv_path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)

if __name__ == '__main__':
    main()
