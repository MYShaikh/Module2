"""
Theory - relation between the images of a 3-D point P in two cameras.

Camera 1 is static and defines the world frame. Camera 2 sits at a distance
(baseline) from camera 1 and is rotated obliquely. With

    K1, K2 : intrinsic matrices          (from single-camera calibration)
    R, t   : rigid motion  P2 = R @ P1 + t  (camera-1 coords -> camera-2 coords,
             from stereo calibration; camera-2 centre is C2 = -R.T @ t)

the projections are  Z1 * x1 = K1 @ P1  and  Z2 * x2 = K2 @ (R @ P1 + t),
with x_i = [u_i, v_i, 1]. Eliminating P1 = Z1 * inv(K1) @ x1 gives the
point-transfer relation derived in docs/theory.md:

    Z2 * x2 = Z1 * (K2 @ R @ inv(K1)) @ x1 + K2 @ t                    (*)

and, eliminating both depths, the epipolar constraint

    x2.T @ F @ x1 = 0,   F = inv(K2).T @ [t]x @ R @ inv(K1),  E = [t]x @ R

This module checks every formula numerically against OpenCV on a randomly
generated oblique two-camera rig, and produces a fully worked example that can
be pasted into the report ("show by example").
"""

from __future__ import annotations

import cv2
import numpy as np


def skew(t: np.ndarray) -> np.ndarray:
    """[t]x such that skew(t) @ v == np.cross(t, v)."""
    tx, ty, tz = np.asarray(t, dtype=np.float64).ravel()
    return np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]], dtype=np.float64)


def rotation_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """R = Rz(roll) @ Rx(pitch) @ Ry(yaw)  (yaw about the vertical Y axis)."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def make_K(f: float, cx: float, cy: float, aspect: float = 1.0) -> np.ndarray:
    return np.array([[f, 0, cx], [0, f * aspect, cy], [0, 0, 1]], dtype=np.float64)


def project(K: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ideal pinhole projection. Returns (pixels (N,2), depths (N,))."""
    q = (K @ P.T).T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def transfer(x1: np.ndarray, Z1: np.ndarray, K1, K2, R, t) -> tuple[np.ndarray, np.ndarray]:
    """Equation (*): predict pixel in camera 2 from pixel + depth in camera 1."""
    H_inf = K2 @ R @ np.linalg.inv(K1)
    x1h = np.column_stack([x1, np.ones(len(x1))])
    rhs = Z1[:, None] * (H_inf @ x1h.T).T + (K2 @ t)[None, :]
    Z2 = rhs[:, 2]
    return rhs[:, :2] / Z2[:, None], Z2


def triangulate(x1, x2, K1, K2, R, t) -> np.ndarray:
    """
    Recover P1 from a matched pixel pair by solving (*) for the two depths:
        [H_inf x1 , -x2] [Z1, Z2]^T = -K2 t      (3 equations, 2 unknowns, least squares)
    """
    H_inf = K2 @ R @ np.linalg.inv(K1)
    Kinv = np.linalg.inv(K1)
    out = []
    for a, b in zip(x1, x2):
        a_h, b_h = np.array([*a, 1.0]), np.array([*b, 1.0])
        A = np.column_stack([H_inf @ a_h, -b_h])
        Z, *_ = np.linalg.lstsq(A, -(K2 @ t), rcond=None)
        out.append(Z[0] * Kinv @ a_h)
    return np.array(out)


def fundamental(K1, K2, R, t) -> tuple[np.ndarray, np.ndarray]:
    E = skew(t) @ R
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    return F / np.linalg.norm(F), E


def verify(seed: int = 7, n_points: int = 50, yaw=30.0, pitch=5.0, roll=3.0,
           baseline=(-0.8, 0.05, 0.2)) -> dict:
    """
    Build an oblique rig, generate points visible to both cameras and check:
      1. point transfer (*) reproduces camera-2 pixels
      2. epipolar constraint with the derived F
      3. derived F equals OpenCV's 8-point F (up to scale)
      4. triangulation from (*) recovers P
      5. special case t=0 -> pure homography K2 R K1^-1
      6. special case planar scene -> H = K2 (R + t n^T / d) K1^-1
    """
    rng = np.random.default_rng(seed)
    K1 = make_K(3000.0, 2016.0, 1512.0)          # e.g. 12 MP phone
    K2 = make_K(2800.0, 1980.0, 1490.0, 1.001)   # a different camera
    R = rotation_ypr(yaw, pitch, roll)
    C2 = np.array(baseline, dtype=np.float64)    # camera-2 centre in camera-1 frame (m)
    t = -R @ C2

    # random points 2.5-6 m in front of camera 1, kept inside both images
    pts, tries = [], 0
    while len(pts) < n_points:
        tries += 1
        if tries > 50000:
            raise ValueError("camera 2 does not see the region in front of camera 1; "
                             "reduce the rotation or the baseline")
        Z = rng.uniform(2.5, 6.0)
        P = np.array([rng.uniform(-0.5, 0.5) * Z, rng.uniform(-0.35, 0.35) * Z, Z])
        P2 = R @ P + t
        if P2[2] <= 0.1:
            continue
        (u2, v2), = project(K2, P2[None])[0]
        if 0 <= u2 < 4032 and 0 <= v2 < 3024:
            pts.append(P)
    P1 = np.array(pts)
    P2 = (R @ P1.T).T + t
    x1, Z1 = project(K1, P1)
    x2, Z2 = project(K2, P2)

    # 1. transfer
    x2_pred, Z2_pred = transfer(x1, Z1, K1, K2, R, t)
    transfer_err = np.linalg.norm(x2_pred - x2, axis=1)

    # 2. epipolar
    F, E = fundamental(K1, K2, R, t)
    x1h = np.column_stack([x1, np.ones(len(x1))])
    x2h = np.column_stack([x2, np.ones(len(x2))])
    lines2 = (F @ x1h.T).T                       # epipolar lines in image 2
    d_line = np.abs(np.sum(lines2 * x2h, axis=1)) / np.linalg.norm(lines2[:, :2], axis=1)

    # 3. OpenCV fundamental matrix from the correspondences
    F_cv, _ = cv2.findFundamentalMat(x1, x2, cv2.FM_8POINT)
    F_cv = F_cv / np.linalg.norm(F_cv)
    F_diff = min(np.linalg.norm(F_cv - F), np.linalg.norm(F_cv + F))

    # 4. triangulation
    P_rec = triangulate(x1, x2, K1, K2, R, t)
    tri_err = np.linalg.norm(P_rec - P1, axis=1)

    # 5. pure rotation homography
    H_inf = K2 @ R @ np.linalg.inv(K1)
    xr, _ = project(K2, (R @ P1.T).T)
    q = (H_inf @ x1h.T).T
    rot_err = np.linalg.norm(q[:, :2] / q[:, 2:3] - xr, axis=1)

    # 6. planar scene  n^T P1 = d  (a wall 4 m away, slightly tilted)
    n = np.array([0.1, 0.0, 1.0]); n /= np.linalg.norm(n); d = 4.0
    Pp = []
    for _ in range(30):
        X, Y = rng.uniform(-1.5, 1.5), rng.uniform(-1, 1)
        Zp = (d - n[0] * X - n[1] * Y) / n[2]
        Pp.append([X, Y, Zp])
    Pp = np.array(Pp)
    xp1, _ = project(K1, Pp)
    xp2, _ = project(K2, (R @ Pp.T).T + t)
    H_plane = K2 @ (R + np.outer(t, n) / d) @ np.linalg.inv(K1)
    qp = (H_plane @ np.column_stack([xp1, np.ones(len(xp1))]).T).T
    plane_err = np.linalg.norm(qp[:, :2] / qp[:, 2:3] - xp2, axis=1)

    # Epipoles: e2 = K2 t (image of C1 in cam 2), e1 = K1 C2 (image of C2 in cam 1)
    e2 = K2 @ t; e1 = K1 @ C2

    # Worked example for the report (first point)
    i = 0
    a_h = x1h[i]
    worked = {
        "P1_m": P1[i].tolist(),
        "u1v1_px": x1[i].tolist(), "Z1_m": float(Z1[i]),
        "inv_K1_x1": (np.linalg.inv(K1) @ a_h).tolist(),
        "H_inf_x1": (H_inf @ a_h).tolist(),
        "Z1_H_inf_x1": (Z1[i] * H_inf @ a_h).tolist(),
        "K2_t": (K2 @ t).tolist(),
        "sum": (Z1[i] * H_inf @ a_h + K2 @ t).tolist(),
        "Z2_m": float(Z2_pred[i]),
        "u2v2_pred_px": x2_pred[i].tolist(),
        "u2v2_true_px": x2[i].tolist(),
        "epipolar_x2T_F_x1": float(x2h[i] @ F @ a_h),
    }

    f = lambda a: float(np.max(a))
    return {
        "rig": {
            "K1": K1.tolist(), "K2": K2.tolist(),
            "yaw_pitch_roll_deg": [yaw, pitch, roll],
            "R": R.tolist(), "t": t.tolist(), "C2_m": C2.tolist(),
            "baseline_m": float(np.linalg.norm(C2)),
            "H_inf": H_inf.tolist(), "E": E.tolist(), "F": F.tolist(),
            "epipole_img1_px": (e1[:2] / e1[2]).tolist() if abs(e1[2]) > 1e-12 else "at infinity",
            "epipole_img2_px": (e2[:2] / e2[2]).tolist() if abs(e2[2]) > 1e-12 else "at infinity",
        },
        "n_points": int(n_points),
        "checks": {
            "transfer_max_px": f(transfer_err),
            "depth_Z2_max_m": f(np.abs(Z2_pred - Z2)),
            "epipolar_line_dist_max_px": f(d_line),
            "F_vs_opencv_8point_frobenius": float(F_diff),
            "triangulation_max_m": f(tri_err),
            "pure_rotation_homography_max_px": f(rot_err),
            "plane_homography_max_px": f(plane_err),
        },
        "worked_example": worked,
    }


if __name__ == "__main__":  # quick self-test
    import json
    print(json.dumps(verify()["checks"], indent=2))
