"""Extra analysis for the paper (runs on saved results, no GPU needed).

A. Column-norm vs singular-value inequalities on every ground pixel.
B. Stage 2: which rule wins on pixels where the two rules really disagree.
C. Stage 2: LOD quantisation and residual bias of the GPU against the SVD rule.
D. Stage 3/4: distribution of rho in the quality mask, PSNR per rho bin.
Run: python deep_analysis.py [nvidia|intel|other]
"""
import os, sys, json
import numpy as np
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2
from lod import lod_rules, valid_mask

TAG = sys.argv[1] if len(sys.argv) > 1 else 'nvidia'   # results/stage2/<TAG>, stage4/<TAG>
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
meta = json.load(open(os.path.join(R, 'stage2', TAG, 'meta.json')))
W, H = meta['W'], meta['H']; x, y = pixel_grid(W, H)
MAXL = np.log2(meta['tex_size'])

def scene(roll):
    Hm = homography(W, H, meta['fov_y'], meta['pitch'], roll, meta['cam_h'], meta['tex_scale'])
    uv, J, w = map_and_jacobian(Hm, x, y)
    s1, s2, u1 = svd2x2(J)
    P = np.linalg.norm(J, axis=-2)
    return J, w, s1, s2, P

print('A. inequalities (ground pixels, s1<1024)')
for roll in [0, 15, 30, 45]:
    J, w, s1, s2, P = scene(roll)
    g = (w < 0) & (s1 < 1024)
    Px, Py = P[..., 0][g], P[..., 1][g]; a, b = s1[g], s2[g]
    pmax, pmin = np.maximum(Px, Py), np.minimum(Px, Py)
    det = np.abs(np.linalg.det(J[g]))
    c = np.einsum('ni,ni->n', J[g][:, :, 0], J[g][:, :, 1]) / (Px * Py)
    theta = np.degrees(np.arccos(np.clip(np.abs(c), 0, 1)))   # angle between columns, 0..90
    rel = lambda e: np.max(np.abs(e))
    print(f'roll {roll:2d}: viol s2<=Pmin {np.sum(pmin < b*(1-1e-9))}, Pmax<=s1 {np.sum(pmax > a*(1+1e-9))}, '
          f'Pmax>=s1/sqrt2 {np.sum(pmax < a/np.sqrt(2)*(1-1e-9))} | '
          f'max relerr frob {rel((Px**2+Py**2)/(a**2+b**2)-1):.1e}, area {rel(Px*Py*np.sin(np.radians(theta))/(a*b)-1):.1e}, det {rel(det/(a*b)-1):.1e} | '
          f'col angle median {np.median(theta):.1f} deg, p5 {np.percentile(theta,5):.1f} | '
          f'log2(s1/Pmax) median {np.median(np.log2(a/pmax)):.3f} max {np.max(np.log2(a/pmax)):.3f} | '
          f'rho_spec/rho_svd median {np.median((pmax/pmin)/(a/b)):.3f}')

print('\nB. stage 2 decisive pixels: |lam_spec - lam_svdc| > 0.25')
for roll in [0, 15, 30, 45]:
    J, w, s1, s2, P = scene(roll)
    for af in [1, 2, 4, 8, 16]:
        d = np.load(os.path.join(R, 'stage2', TAG, f'roll{roll}_af{af}.npz'))
        m = d['mask'] & valid_mask(w, s1)
        L = lod_rules(J, s1, s2, af, MAXL)
        ls, lc = L['spec'], L['svdc']
        lg = d['lod']
        k = m & (np.abs(ls - lc) > 0.25)
        if k.sum() == 0:
            print(f'roll {roll:2d} AF {af:2d}: no decisive pixels'); continue
        es, ec = np.abs(lg - ls)[k], np.abs(lg - lc)[k]
        print(f'roll {roll:2d} AF {af:2d}: decisive {k.sum():6d} ({100*k.sum()/m.sum():4.1f}%)  'f'median|err| spec {np.median(es):.3f} svd {np.median(ec):.3f}  closer-to-svd {100*np.mean(ec<es):.1f}%')

print('\nC. LOD quantisation and residual vs rho (AF16)')
allres, allrho, allfrac = [], [], []
for roll in [0, 15, 30, 45]:
    J, w, s1, s2, P = scene(roll)
    d = np.load(os.path.join(R, 'stage2', TAG, f'roll{roll}_af16.npz'))
    m = d['mask'] & valid_mask(w, s1)
    lc = lod_rules(J, s1, s2, 16)['svdc']
    inside = m & (lc > 0.05) & (lc < MAXL - 0.05)
    allres.append((d['lod'] - lc)[inside]); allrho.append((s1 / s2)[inside])
    allfrac.append(d['lod'][inside])
res, rho, lod = map(np.concatenate, (allres, allrho, allfrac))
fr = (lod * 256) % 1
print(f'distinct LOD values: {np.unique(lod).size}; frac of lod*256 within 1e-3 of integer: {100*np.mean((fr<1e-3)|(fr>1-1e-3)):.1f}%')
for st in [256, 64, 32, 16]:
    q = lod * st; print(f'  multiple of 1/{st}: {100*np.mean(np.abs(q-np.round(q))<1e-3):.1f}%')
print(f'signed residual GPU - svd: median {np.median(res):+.3f}, mean {res.mean():+.3f}, std {res.std():.3f}')
for lo, hi in [(1,1.5),(1.5,2),(2,3),(3,4),(4,6),(6,8),(8,12),(12,16),(16,32),(32,1e9)]:
    b = (rho >= lo) & (rho < hi)
    if b.sum(): print(f'  rho [{lo:>4},{hi:>4}): n {b.sum():6d}  median signed {np.median(res[b]):+.3f}  median|.| {np.median(np.abs(res[b])):.3f}')

print('\nD. quality mask (sigma1<=32)')
def psnr(a, b): return 10*np.log10(1/np.mean((a-b)**2))
for roll in [0, 15, 30, 45]:
    J, w, s1, s2, P = scene(roll)
    q = np.load(os.path.join(R, 'stage3', f'roll{roll}.npz'))
    m = q['mask']; r = (s1/s2)[m]
    g16 = np.load(os.path.join(R, 'stage4', TAG, f'roll{roll}_af16.npz'))['img'][m].astype(float)
    g4 = np.load(os.path.join(R, 'stage4', TAG, f'roll{roll}_af4.npz'))['img'][m].astype(float)
    gt = q['gt'][m]
    print(f'roll {roll:2d}: rho max {r.max():.2f} p99 {np.percentile(r,99):.2f} >2 {100*np.mean(r>2):.0f}% >4 {100*np.mean(r>4):.1f}%  '
          f'PSNR GPU16 vs PySVD {psnr(g16, q["svd_af"][m]):.1f} dB, GPU4 vs GPU16 {psnr(g4,g16):.1f} dB')
    for lo, hi in [(1,2),(2,3),(3,4),(4,99)]:
        b = (r>=lo)&(r<hi)
        if b.sum() < 500: continue
        s = ' '.join(f'{k} {psnr(q[k][m][b], gt[b]):5.1f}' for k in ['isotropic','spec_af','svd_af_ceil','svd_af'])
        print(f'    rho [{lo},{hi}) n {b.sum():6d}: {s}  gpu16 {psnr(g16[b], gt[b]):5.1f}')
