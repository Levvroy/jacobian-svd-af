"""Numbers that appear in the paper text but not in any table, recomputed from saved results.

ref    : convergence of the stage-3 reference, 32x32 vs 64x64 supersamples (PSNR between them)
ints   : share of LOD readbacks that are exact integers (Intel GL vs RTX 5050 GL)
blend  : Vulkan readback passed through the Intel GL blend w(f) vs the Intel GL readback
port   : OpenGL vs wgpu (Vulkan, D3D12) LOD readback on the same GPU

Output: ../results/text_numbers.csv (one row per check and configuration; reruns replace rows)
Run: python text_numbers.py ints blend port      (fast, uses saved .npz)
     python text_numbers.py ref 0                (slow: 64x64 reference for roll 0)
"""
import os, sys, csv
import numpy as np
from lod import readback_blend

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
OUT = os.path.join(R, 'text_numbers.csv')
ROLLS, AFS = [0, 15, 30, 45], [1, 2, 4, 8, 16]
A_INTEL_GL = 0.1675 # plateau of w(f), results/blend/gl_intel

def lod(tag, roll, af):
    z = np.load(os.path.join(R, 'stage2', tag, f'roll{roll}_af{af}.npz'))
    return z['lod'], z['mask']

def blend(lam, a):
    return readback_blend(lam, a, 10.0) # 11 mip levels, max LOD 10

def check_ints():
    rows = []
    for tag in ['intel', 'nvidia']:
        for roll in ROLLS:
            for af in AFS:
                l, m = lod(tag, roll, af)
                v = l[m]
                rows.append(dict(check='ints', config=f'{tag} roll{roll} af{af}', value=f'{100 * np.mean(v == np.round(v)):.1f}', unit='% exact integers'))
    return rows

def check_blend():
    rows = []
    for roll in ROLLS:
        for af in AFS:
            lv, mv = lod('wgpu_vulkan_intel', roll, af)
            lg, mg = lod('intel', roll, af)
            m = mv & mg
            e = np.abs(blend(lv[m], A_INTEL_GL) - lg[m])
            rows.append(dict(check='blend', config=f'intel VK->GL roll{roll} af{af}', value=f'{np.median(e):.4f}', unit='median |level|'))
    return rows

def check_port():
    rows = []
    for gl, wg in [('nvidia', 'wgpu_vulkan_nvidia'), ('nvidia', 'wgpu_d3d12_nvidia'), ('intel', 'wgpu_d3d12_intel')]:
        for roll in ROLLS:
            for af in AFS:
                la, ma = lod(gl, roll, af); lb, mb = lod(wg, roll, af)
                m = ma & mb
                if gl == 'intel': # GL readback has the narrowed blend
                    lb = blend(lb, A_INTEL_GL)
                rows.append(dict(check='port', config=f'{gl} GL vs {wg} roll{roll} af{af}', value=f'{np.median(np.abs(la[m] - lb[m])):.4f}', unit='median |level|'))
    return rows

def check_ref(rolls):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import quality_eval as q
    from scene import homography, pixel_grid
    rows = []
    x, y = pixel_grid(q.W, q.H_PX)
    for roll in rolls:
        z = np.load(os.path.join(R, 'stage3', f'roll{roll}.npz'))
        m, gt32 = z['mask'], z['gt'][z['mask']]
        Hm = homography(q.W, q.H_PX, q.FOV_Y, q.PITCH, roll, q.CAM_H, q.TEX_SCALE)
        q.S = 64
        gt64 = q.ground_truth(Hm, x[m], y[m], chunk=1000)
        rows.append(dict(check='ref', config=f'roll{roll} S32 vs S64', value=f'{q.psnr(gt32, gt64):.1f}', unit='dB'))
        print(rows[-1], flush=True)
    return rows

def main():
    args = sys.argv[1:] or ['ints', 'blend', 'port']
    new = []
    if 'ints' in args: new += check_ints()
    if 'blend' in args: new += check_blend()
    if 'port' in args: new += check_port()
    if 'ref' in args: new += check_ref([int(a) for a in args if a.isdigit()] or ROLLS)
    old = list(csv.DictReader(open(OUT))) if os.path.exists(OUT) else []
    keys = {(r['check'], r['config']) for r in new}
    rows = [r for r in old if (r['check'], r['config']) not in keys] + new
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['check', 'config', 'value', 'unit'])
        w.writeheader(); w.writerows(rows)
    for c in ['ints', 'blend', 'port', 'ref']:
        v = [r for r in rows if r['check'] == c]
        if v:
            vals = [float(r['value']) for r in v]
            print(f'{c:5s}: n={len(v):2d}  min {min(vals)}  max {max(vals)}  ({v[0]["unit"]})')

if __name__ == '__main__':
    main()
