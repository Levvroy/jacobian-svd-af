"""Ground-plane scene: screen pixel -> texture coordinate is a homography H.

Camera convention (OpenCV-style): x right, y down, z forward.
World: z up, ground plane z = 0, texture coords (u, v) = TEX_SCALE * (X, Y).
"""
import numpy as np

def camera_rotation(pitch_deg, roll_deg):
    """Rows of R are the camera axes expressed in world coordinates."""
    p, r = np.radians(pitch_deg), np.radians(roll_deg)
    f = np.array([0.0, np.cos(p), -np.sin(p)])          # forward, tilted down
    x = np.array([1.0, 0.0, 0.0])                       # right
    y = np.cross(f, x)                                  # down
    # roll the camera about its forward axis
    xr = np.cos(r) * x + np.sin(r) * y
    yr = -np.sin(r) * x + np.cos(r) * y
    return np.stack([xr, yr, f])

def intrinsics(width, height, fov_y_deg):
    fy = 0.5 * height / np.tan(np.radians(fov_y_deg) / 2)
    return np.array([[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1.0]])

def homography(width, height, fov_y_deg, pitch_deg, roll_deg, cam_height, tex_scale):
    """H maps homogeneous pixel [x, y, 1] to homogeneous texture [u, v, w]."""
    K = intrinsics(width, height, fov_y_deg)
    R = camera_rotation(pitch_deg, roll_deg)
    C = np.array([0.0, 0.0, cam_height])
    # ray d = R^T K^-1 p hits z = 0 at X = C + t d with t = -Cz / dz:
    # [X, Y, 1] ~ [Cx dz - Cz dx, Cy dz - Cz dy, dz]
    M = np.array([[-C[2], 0, C[0]], [0, -C[2], C[1]], [0, 0, 1.0]])
    S = np.diag([tex_scale, tex_scale, 1.0])
    return S @ M @ R.T @ np.linalg.inv(K)

def pixel_grid(width, height):
    """Pixel centres (x + 0.5, y + 0.5) as arrays of shape (height, width)."""
    return np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)

def map_and_jacobian(H, x, y):
    """Texture coords and analytic 2x2 Jacobian d(u,v)/d(x,y) per pixel.

    With p = H [x, y, 1]^T, u = p0/p2 and v = p1/p2, the quotient rule gives
    du/dx = (H00 p2 - p0 H20) / p2^2, and similarly for the other entries.
    p2 equals the ray z-component, so p2 < 0 means the ray hits the ground.
    """
    p = np.einsum('ij,jhw->ihw', H, np.stack([x, y, np.ones_like(x)]))
    w = p[2]
    uv = p[:2] / w
    J = np.empty(x.shape + (2, 2))
    for i in range(2):          # row: u or v
        for j in range(2):      # column: d/dx or d/dy
            J[..., i, j] = (H[i, j] * w - p[i] * H[2, j]) / w**2
    return uv, J, w
