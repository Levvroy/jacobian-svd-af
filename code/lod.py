"""LOD rules, pixel mask and trilinear blend shared by the analysis scripts.

spec : lambda = log2(Pmax / N),  N = min(ceil(Pmax/Pmin), af)   (column norms, EXT spec)
svd  : lambda = log2(s1 / N),    N = min(ceil(s1/s2), af)       (singular values, with ceil)
svdc : lambda = log2(s1 / min(s1/s2, af))                       (no ceil, the rule the GPUs match)
"""
import numpy as np


def lod_rules(J, s1, s2, af, max_level=None):
    """The three LOD predictions for every pixel, optionally clamped to [0, max_level]."""
    P = np.linalg.norm(J, axis=-2)                     # column norms Px, Py
    pmax, pmin = P.max(-1), np.maximum(P.min(-1), 1e-12)
    s2 = np.maximum(s2, 1e-12)
    L = dict(spec=np.log2(pmax / np.minimum(np.ceil(pmax / pmin), af)),
             svd=np.log2(s1 / np.minimum(np.ceil(s1 / s2), af)),
             svdc=np.log2(s1 / np.minimum(s1 / s2, af)))
    if max_level is not None:
        L = {k: np.clip(v, 0, max_level) for k, v in L.items()}
    return L


def valid_mask(w, s1, border=2):
    """Ground pixels (p2 < 0) below the horizon band (s1 < 1024), without a border
    of `border` pixels where the GPU's quad derivatives are unreliable."""
    m = (w < 0) & (s1 < 1024)
    if border:
        m[:border] = m[-border:] = False
        m[:, :border] = m[:, -border:] = False
    return m


def readback_blend(lam, a, max_level):
    """Value read back from a mip texture whose level k stores k, when the driver
    blends with w(f) = clip((f - a) / (1 - 2a), 0, 1). a = 0 is plain trilinear."""
    if a == 0:
        return lam
    k = np.floor(lam); f = lam - k
    return np.where(lam >= max_level, max_level, k + np.clip((f - a) / (1 - 2 * a), 0, 1))
