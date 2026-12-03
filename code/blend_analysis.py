"""Stage 2b: trilinear blend curve and blend-aware LOD comparison.

The LOD probe returns floor(lam) + w(frac(lam)). compare_lod.py assumes w(f) = f
(plain trilinear). This script measures w(f) from the readback, fits a narrowed
ramp w(f) = clip((f - a) / (1 - 2a), 0, 1), and redoes the rule comparison with
that blend applied to every prediction.
Run: python blend_analysis.py intel      (or nvidia)
Output: ../results/stage2/<tag>/blend_curve.csv, lod_comparison_blend.csv
"""
import os, sys, csv, json
import numpy as np
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2
from lod import lod_rules, valid_mask, readback_blend

tag = sys.argv[1] if len(sys.argv) > 1 else 'intel'
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'stage2')
meta = json.load(open(os.path.join(R, tag, 'meta.json')))
W, H = meta['W'], meta['H']; x, y = pixel_grid(W, H)
MAXL = np.log2(meta['tex_size'])
ROLLS, AFS = [0, 15, 30, 45], [1, 2, 4, 8, 16]

def rules(roll, af):
    Hm = homography(W, H, meta['fov_y'], meta['pitch'], roll, meta['cam_h'], meta['tex_scale'])
    _, J, w = map_and_jacobian(Hm, x, y)
    s1, s2, _ = svd2x2(J)
    L = lod_rules(J, s1, s2, af, MAXL)
    L['keep'] = valid_mask(w, s1)
    return L

def load(roll, af):
    d = np.load(os.path.join(R, tag, f'roll{roll}_af{af}.npz')); return d['lod'], d['mask']

# 1. blend curve, measured where the rule is known to fit: 1x -> spec (=log2 Pmax at 1x) or svdc, 16x -> svdc
rule1x = 'spec' if tag != 'nvidia' else 'svdc'
curve_rows, fits = [], {}
for af, rule in [(1, rule1x), (16, 'svdc')]:
    F, G = [], []
    for roll in ROLLS:
        L = rules(roll, af); lam = L[rule]; g, m = load(roll, af)
        m = m & L['keep'] & (lam > 0.02) & (lam < MAXL - 0.02)
        k = np.floor(lam[m]); F.append(lam[m] - k); G.append(g[m] - k)
    f, g = np.concatenate(F), np.concatenate(G)
    bins = np.linspace(0, 1, 21)
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (f >= lo) & (f < hi)
        curve_rows.append(dict(af=af, rule=rule, frac_mid=f'{(lo+hi)/2:.3f}', median_w=f'{np.median(g[s]):.3f}', n=int(s.sum())))
    grid = np.arange(0, 0.45, 0.005)
    errs = [np.median(np.abs(g - np.clip((f - a) / (1 - 2 * a), 0, 1))) for a in grid]
    fits[af] = (grid[int(np.argmin(errs))], min(errs), np.median(np.abs(g - f)))
    print(f'af{af:2d} ({rule}): best a = {fits[af][0]:.3f}, median|resid| {fits[af][1]:.3f} (plain trilinear: {fits[af][2]:.3f})')
with open(os.path.join(R, tag, 'blend_curve.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(curve_rows[0])); wr.writeheader(); wr.writerows(curve_rows)

# 2. rule comparison with the fitted blend
a = round(float(np.mean([fits[1][0], fits[16][0]])), 3)
rows = []
for roll in ROLLS:
    for af in AFS:
        L = rules(roll, af); g, m = load(roll, af); m = m & L.pop('keep')
        E = {k: np.abs(g - readback_blend(v, a, MAXL))[m] for k, v in L.items()}
        dec = (np.abs(L['spec'] - L['svdc']) > 0.25)[m]
        r = dict(roll_deg=roll, af=af, blend_a=a)
        for k in E:
            r[f'median_abs_err_{k}'] = f'{np.median(E[k]):.3f}'; r[f'p95_abs_err_{k}'] = f'{np.percentile(E[k], 95):.3f}'
        r['decisive_pct'] = f'{100 * dec.mean():.1f}'
        r['closer_to_svdc_pct'] = f'{100 * np.mean(E["svdc"][dec] < E["spec"][dec]):.1f}' if dec.any() else ''
        rows.append(r); print(r)
with open(os.path.join(R, tag, 'lod_comparison_blend.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
