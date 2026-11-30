import numpy as np

def svd2x2(J):
    J = np.asarray(J, dtype=np.float64)
    M = J @ np.swapaxes(J, -1, -2)
    a, b, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 1]
    half_tr = 0.5 * (a + d)
    disc = np.sqrt(np.maximum(0.25 * (a - d) ** 2 + b * b, 0.0))
    lam1 = half_tr + disc
    lam2 = np.maximum(half_tr - disc, 0.0)
    phi = 0.5 * np.arctan2(2.0 * b, a - d)
    u1 = np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    return np.sqrt(lam1), np.sqrt(lam2), u1

if __name__ == "__main__":
    rng = np.random.default_rng(2123)
    Js = rng.normal(size=(100000, 2, 2))
    Js[:10] = [[1, 0], [0, 1]]
    Js[10] = [[3, 0], [0, 0]]
    s1, s2, u1 = svd2x2(Js)
    ref = np.linalg.svd(Js, compute_uv=False)
    err = max(np.abs(s1 - ref[:, 0]).max(), np.abs(s2 - ref[:, 1]).max())
    Ju = np.linalg.norm(np.einsum('nji,nj->ni', Js, u1), axis=-1)
    print(f"max |sigma - numpy|  = {err:.3e}")
    print(f"max ||J^T u1|-sigma1| = {np.abs(Ju - s1).max():.3e}")
