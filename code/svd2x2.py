import numpy as np

def svd2x2(J):
    """Singular values s1 >= s2 and major left singular vector u1 of 2x2 matrices.

    s1^2 is the larger eigenvalue of J J^T. s2 is taken as |det J| / s1
    (since s1 * s2 = |det J|), which avoids the cancellation in tr/2 - disc
    when J is nearly singular.
    """
    J = np.asarray(J, dtype=np.float64)
    M = J @ np.swapaxes(J, -1, -2)
    a, b, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 1]
    half_tr = 0.5 * (a + d)
    disc = np.sqrt(np.maximum(0.25 * (a - d) ** 2 + b * b, 0.0))
    s1 = np.sqrt(half_tr + disc)
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    s2 = np.where(s1 > 0, np.abs(det) / np.where(s1 > 0, s1, 1.0), 0.0)
    phi = 0.5 * np.arctan2(2.0 * b, a - d)
    u1 = np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    return s1, s2, u1

if __name__ == "__main__":
    rng = np.random.default_rng(2123)
    Js = rng.normal(size=(100000, 2, 2))
    Js[:10] = [[1, 0], [0, 1]]
    Js[10] = [[3, 0], [0, 0]]
    Js[11] = [[1, 1], [1, 1 + 1e-7]]          # nearly singular
    s1, s2, u1 = svd2x2(Js)
    ref = np.linalg.svd(Js, compute_uv=False)
    err = max(np.abs(s1 - ref[:, 0]).max(), np.abs(s2 - ref[:, 1]).max())
    rel2 = np.abs(s2[11] - ref[11, 1]) / ref[11, 1]
    Ju = np.linalg.norm(np.einsum('nji,nj->ni', Js, u1), axis=-1)
    print(f"max |sigma - numpy|  = {err:.3e}")
    print(f"max ||J^T u1|-sigma1| = {np.abs(Ju - s1).max():.3e}")
    print(f"near-singular case, rel. error of sigma2 = {rel2:.3e}")
