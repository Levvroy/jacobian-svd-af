"""Fig. 1: column-norm anisotropy estimate vs the true ratio rho = s1/s2, as a function of the angle phi between the major right singular vector v1 and the screen x axis. From ||J e_i||^2 = s1^2 (v1.e_i)^2 + s2^2 (v2.e_i)^2. Also checks the formula on random J.
Run: python fig_rho_spec.py   -> ../docs/figures/fig_rho_spec.pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def rho_spec(rho, phi):
    px2 = rho**2 * np.cos(phi)**2 + np.sin(phi)**2 # in units of s2^2
    py2 = rho**2 * np.sin(phi)**2 + np.cos(phi)**2
    return np.sqrt(np.maximum(px2, py2) / np.minimum(px2, py2))

# numerical check against random Jacobians
rng = np.random.default_rng(2123)
J = rng.normal(size=(10000, 2, 2))
U, s, Vt = np.linalg.svd(J)
phi = np.arctan2(Vt[:, 0, 1], Vt[:, 0, 0]) # v1 = first row of V^T
P = np.linalg.norm(J, axis=-2)
err = np.abs(P.max(-1) / P.min(-1) - rho_spec(s[:, 0] / s[:, 1], phi))
print(f'max |rho_spec formula - direct| on 10000 random J: {err.max():.2e}')

phi = np.radians(np.linspace(0, 90, 361))
fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
for r in [2, 4, 8, 16]:
    ax.plot(np.degrees(phi), rho_spec(r, phi), label=rf'$\rho={r}$')
ax.set_yscale('log', base=2)
ax.set_yticks([1, 2, 4, 8, 16]); ax.set_yticklabels(['1', '2', '4', '8', '16'])
ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
ax.set_xlabel(r'angle $\varphi$ of $\mathbf{v}_1$ from screen $x$ axis (deg)', fontsize=8)
ax.set_ylabel(r'$P_{\max}/P_{\min}$', fontsize=8)
ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2, loc='upper center')
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'figures')
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, 'fig_rho_spec.pdf'))
print('saved', os.path.join(out, 'fig_rho_spec.pdf'))
