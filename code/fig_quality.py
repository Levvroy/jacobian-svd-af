"""Figure for stage 3: crops of ground truth and filters (roll 30), plus |error| maps."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'stage3')
d = np.load(os.path.join(base, 'roll30.npz'))
names = [('gt', 'ground truth (32x32 SS)'), ('isotropic', 'isotropic'), ('spec_af', 'spec-AF 16x'), ('svd_af', 'SVD-AF 16x')]
fig, ax = plt.subplots(2, 4, figsize=(12, 4.6), constrained_layout=True)
for k, (key, title) in enumerate(names):
    ax[0, k].imshow(d[key], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax[0, k].set_title(title, fontsize=10)
    if key != 'gt':
        im = ax[1, k].imshow(np.abs(d[key] - d['gt']), cmap='inferno', vmin=0, vmax=0.5)
    for a in ax[:, k]:
        a.set_xticks([]); a.set_yticks([])
ax[1, 0].axis('off')
fig.colorbar(im, ax=ax[1, 1:], shrink=0.8, label='|error|')
fig.savefig(os.path.join(base, 'fig_quality_roll30.png'), dpi=150)
