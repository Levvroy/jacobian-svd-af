"""Summary of the LOD rule per GPU and graphics API (Table III of the paper).

For every results/stage2/<tag> folder: median |error| of each rule at 1x and 16x,
as a range over the four roll angles, and the share of 'decisive' pixels
(|spec - svdc| > 0.25 levels) that are closer to the SVD rule without ceiling,
over 2x..16x. Intel OpenGL is evaluated with the fitted blend plateau
(blend_analysis.py); all other folders with plain trilinear.
Run: python table_gpu_api.py   -> ../results/summary_gpu_api.csv
"""
import os, csv, json
import numpy as np
from scene import homography, pixel_grid, map_and_jacobian
from svd2x2 import svd2x2
from lod import lod_rules, valid_mask, readback_blend

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
TAGS = [('nvidia', 'RTX 5050', 'OpenGL', 0.0), ('wgpu_vulkan_nvidia', 'RTX 5050', 'Vulkan', 0.0), ('wgpu_d3d12_nvidia', 'RTX 5050', 'D3D12', 0.0), ('intel', 'Arc 140T', 'OpenGL', 0.17), ('wgpu_vulkan_intel', 'Arc 140T', 'Vulkan', 0.0), ('wgpu_d3d12_intel', 'Arc 140T', 'D3D12', 0.0)]

rows = []
for tag, gpu, api, a in TAGS:
    meta = json.load(open(os.path.join(R, 'stage2', tag, 'meta.json')))
    W, H = meta['W'], meta['H']; x, y = pixel_grid(W, H); maxl = np.log2(meta['tex_size'])
    E = {}; dec_n = dec_c = 0
    for roll in [0, 15, 30, 45]:
        Hm = homography(W, H, meta['fov_y'], meta['pitch'], roll, meta['cam_h'], meta['tex_scale'])
        _, J, w = map_and_jacobian(Hm, x, y); s1, s2, _ = svd2x2(J)
        for af in [1, 2, 4, 8, 16]:
            d = np.load(os.path.join(R, 'stage2', tag, f'roll{roll}_af{af}.npz'))
            m = d['mask'] & valid_mask(w, s1)
            L = lod_rules(J, s1, s2, af, maxl)
            e = {k: np.abs(d['lod'] - readback_blend(v, a, maxl))[m] for k, v in L.items()}
            for k in e:
                E.setdefault((af, k), []).append(np.median(e[k]))
            if af > 1:
                dec = (np.abs(L['spec'] - L['svdc']) > 0.25)[m]
                dec_n += dec.sum(); dec_c += (e['svdc'][dec] < e['spec'][dec]).sum()
    rng = lambda k: f'{min(E[k]):.3f}-{max(E[k]):.3f}'
    rows.append(dict(gpu=gpu, api=api, blend_a=a, af1_spec=rng((1, 'spec')), af1_svd=rng((1, 'svdc')), af16_spec=rng((16, 'spec')), af16_svd_ceil=rng((16, 'svd')), af16_svd=rng((16, 'svdc')), decisive_closer_to_svd_pct=f'{100 * dec_c / dec_n:.1f}'))
    print(rows[-1])
with open(os.path.join(R, 'summary_gpu_api.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
