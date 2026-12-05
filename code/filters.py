"""Texture filters in numpy: mip pyramid, trilinear lookup, isotropic, spec-AF (column norms, EXT_texture_filter_anisotropic) and SVD-AF.

Texel coordinates (u, v) are in level-0 texels; the texture wraps (REPEAT).
"""
import numpy as np
from svd2x2 import svd2x2

def checkerboard(size=1024, period=8):
    i = np.arange(size) // (period // 2)
    return ((i[:, None] + i[None, :]) % 2).astype(np.float64) # values 0/1, linear

def build_pyramid(tex):
    """Box-filtered mip chain, level 0 = full resolution."""
    levels = [tex]
    while levels[-1].shape[0] > 1:
        t = levels[-1]
        levels.append(0.25 * (t[0::2, 0::2] + t[1::2, 0::2] + t[0::2, 1::2] + t[1::2, 1::2]))
    return levels

def bilinear(level_tex, u, v):
    """Bilinear lookup; u, v in texels of this level, texel centres at k + 0.5."""
    n = level_tex.shape[0]
    x, y = u - 0.5, v - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    x0 = x0.astype(np.int64) % n; y0 = y0.astype(np.int64) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    t = level_tex
    return ((1 - fx) * (1 - fy) * t[y0, x0] + fx * (1 - fy) * t[y0, x1] + (1 - fx) * fy * t[y1, x0] + fx * fy * t[y1, x1])

def trilinear(pyr, u, v, lam):
    """Sample at fractional LOD lam (clamped to the pyramid)."""
    lam = np.clip(lam, 0, len(pyr) - 1)
    l0 = np.floor(lam).astype(np.int64)
    f = lam - l0
    out = np.zeros_like(u)
    for k in np.unique(l0):
        m = l0 == k
        a = bilinear(pyr[k], u[m] / 2**k, v[m] / 2**k)
        k1 = min(k + 1, len(pyr) - 1)
        b = bilinear(pyr[k1], u[m] / 2**k1, v[m] / 2**k1)
        out[m] = (1 - f[m]) * a + f[m] * b
    return out

def _line_taps(pyr, u, v, axis, n, lam, max_n):
    """Average of n trilinear taps at uv + axis*(i/(n+1) - 1/2), i = 1..n (spec formula)."""
    acc = np.zeros_like(u)
    for i in range(1, max_n + 1):
        on = i <= n # pixels that use this tap
        if not on.any():
            break
        # tap position for each pixel's own n: i/(n+1) - 1/2
        t = i / (n[on] + 1) - 0.5
        acc[on] += trilinear(pyr, u[on] + t * axis[on, 0], v[on] + t * axis[on, 1], lam[on])
    return acc / n

def isotropic(pyr, u, v, J):
    P = np.linalg.norm(J, axis=-2) # column norms
    return trilinear(pyr, u, v, np.log2(np.maximum(P.max(-1), 1e-12)))

def spec_af(pyr, u, v, J, max_aniso=16):
    """EXT_texture_filter_anisotropic: N taps along the longer column of J."""
    P = np.linalg.norm(J, axis=-2)
    pmax, pmin = P.max(-1), np.maximum(P.min(-1), 1e-12)
    n = np.minimum(np.ceil(pmax / pmin), max_aniso).astype(np.int64)
    lam = np.log2(np.maximum(pmax / n, 1e-12))
    col = np.where((P[..., 0] >= P[..., 1])[..., None], J[..., :, 0], J[..., :, 1])
    return _line_taps(pyr, u, v, col, n, lam, max_aniso)

def svd_af(pyr, u, v, J, max_aniso=16):
    """Same tap pattern, but along the ellipse major axis sigma1*u1, with the LOD rule that matched the RTX 5050 in stage 2: log2(s1 / min(s1/s2, max_aniso))."""
    s1, s2, u1 = svd2x2(J)
    rho = np.minimum(s1 / np.maximum(s2, 1e-12), max_aniso)
    n = np.ceil(rho).astype(np.int64)
    lam = np.log2(np.maximum(s1 / rho, 1e-12))
    return _line_taps(pyr, u, v, s1[:, None] * u1, n, lam, max_aniso)

def svd_af_ceil(pyr, u, v, J, max_aniso=16):
    """Ablation: SVD axis and ratio, but the spec's LOD rule log2(s1 / N) with N = ceil. Differs from spec_af only in using (s1, s2, u1) instead of column norms/columns."""
    s1, s2, u1 = svd2x2(J)
    n = np.minimum(np.ceil(s1 / np.maximum(s2, 1e-12)), max_aniso).astype(np.int64)
    lam = np.log2(np.maximum(s1 / n, 1e-12))
    return _line_taps(pyr, u, v, s1[:, None] * u1, n, lam, max_aniso)
