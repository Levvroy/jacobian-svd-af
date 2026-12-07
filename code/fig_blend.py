"""Fig.: trilinear blend weight w(f) measured with an explicit LOD (blend_probe.py, wgpu_probe.py). w = readback - floor(lambda), f = frac(lambda), pooled over levels 0..9.
Run: python fig_blend.py   -> ../docs/figures/fig_blend.pdf
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'blend')
CASES = [('gl_nvidia/blend_f32_lod.csv', 'RTX 5050, OpenGL', '-', 'C0'), ('wgpu_vulkan_intel/blend_r32_lod.csv', 'Arc 140T, Vulkan/D3D12', '--', 'C2'), ('gl_intel/blend_f32_lod.csv', 'Arc 140T, OpenGL', '-', 'C3')]
fig, ax = plt.subplots(figsize=(3.4, 2.1), constrained_layout=True)
for path, label, ls, c in CASES:
    d = np.array([[float(a), float(b)] for a, b in list(csv.reader(open(os.path.join(R, path))))[1:]])
    lam, r = d[:, 0], d[:, 1]
    m = (lam > 0.01) & (lam < 9.99)
    f = lam[m] % 1; w = r[m] - np.floor(lam[m]); o = np.argsort(f)
    ax.plot(f[o], w[o], ls, color=c, lw=1.2, label=label)
ax.plot([0, 1], [0, 1], ':', color='0.5', lw=0.8)
ax.set_xlabel(r'fractional LOD $f$'); ax.set_ylabel(r'blend weight $w(f)$')
ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc='upper left')
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'figures', 'fig_blend.pdf')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out); print('saved', out)
