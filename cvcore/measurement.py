"""
Step 2 - Real-world 2D dimensions of an object from a single calibrated image.

Perspective (pinhole) projection
--------------------------------
A point (X, Y, Z) in the camera frame (Z along the optical axis, in metres)
projects to pixel (u, v) by

        u = fx * X / Z + cx
        v = fy * Y / Z + cy

where fx, fy, cx, cy come from the calibration matrix K (Step 1). Lens
distortion is removed first with cv2.undistortPoints, which returns the ideal
*normalised* coordinates  x_n = X/Z,  y_n = Y/Z.

Inverting the projection for a known depth Z gives the back-projection

        X = Z * (u - cx) / fx = Z * x_n
        Y = Z * (v - cy) / fy = Z * y_n

Assumption: the measured face of the object is a plane parallel to the image
sensor (fronto-parallel) at distance Z from the camera centre. Then every
clicked point shares the same Z, and the real length between two image points
is simply

        L = sqrt((X2 - X1)^2 + (Y2 - Y1)^2)
          ~= Z * pixel_length / f          (when fx ~= fy = f, no distortion)

For a rectangle (4 clicked corners TL, TR, BR, BL):
        width  = mean(|TL-TR|, |BL-BR|)    height = mean(|TL-BL|, |TR-BR|)

Distance convention
-------------------
`distance_type="depth"` : Z is measured along the optical axis to the object
                          plane (the default; equal to the tape-measure distance
                          when the object is centred in the frame).
`distance_type="range"` : the tape measure goes straight from the lens to the
                          object's centre. Then Z = D / sqrt(1 + x_c^2 + y_c^2),
                          with (x_c, y_c) the normalised centroid of the clicks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraModel:
    K: np.ndarray            # 3x3 intrinsic matrix (pixels)
    dist: np.ndarray         # distortion coefficients
    width: int               # calibration image width (pixels)
    height: int              # calibration image height (pixels)

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        return cls(
            K=np.asarray(d["camera_matrix"], dtype=np.float64),
            dist=np.asarray(d["dist_coeffs"], dtype=np.float64).ravel(),
            width=int(d["image_width"]),
            height=int(d["image_height"]),
        )

    def for_image(self, w: int, h: int) -> tuple["CameraModel", str | None]:
        """
        Return a camera model valid for a (w x h) image.

        Same size -> unchanged. Same aspect ratio but different resolution
        (e.g. the phone saved a smaller photo) -> K is scaled. A rotated
        (portrait vs landscape) image cannot be used: the principal point and
        distortion would be on the wrong axes, so we refuse with a clear message.
        """
        if (w, h) == (self.width, self.height):
            return self, None
        if (w > h) != (self.width > self.height):
            raise ValueError(
                f"Image is {w}x{h} but the calibration is {self.width}x{self.height}: the phone was held in "
                "a different orientation. Retake the photo in the same orientation used for calibration."
            )
        sx, sy = w / self.width, h / self.height
        if abs(sx - sy) / max(sx, sy) > 0.01:
            raise ValueError(
                f"Image aspect ratio ({w}x{h}) differs from the calibration ({self.width}x{self.height}); "
                "use the same camera mode / aspect ratio as for calibration."
            )
        K = self.K.copy()
        K[0, 0] *= sx; K[0, 2] *= sx
        K[1, 1] *= sy; K[1, 2] *= sy
        note = f"Calibration was {self.width}x{self.height}; K scaled by {sx:.4f} for this {w}x{h} image."
        return CameraModel(K, self.dist, w, h), note

    @property
    def f_mean(self) -> float:
        return float((self.K[0, 0] + self.K[1, 1]) / 2)


# --------------------------------------------------------------------------- #
# Core geometry
# --------------------------------------------------------------------------- #
def normalize_points(points_px: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Undistort pixel points and return normalised coordinates (X/Z, Y/Z), shape (N, 2)."""
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, cam.K, cam.dist).reshape(-1, 2)


def depth_from_distance(norm_pts: np.ndarray, distance_m: float, distance_type: str) -> float:
    """Convert the measured camera-object distance into optical-axis depth Z."""
    if distance_type == "depth":
        return float(distance_m)
    if distance_type == "range":
        xc, yc = norm_pts.mean(axis=0)
        return float(distance_m / math.sqrt(1.0 + xc * xc + yc * yc))
    raise ValueError("distance_type must be 'depth' or 'range'")


def backproject(points_px, cam: CameraModel, Z: float) -> np.ndarray:
    """Pixel points -> 3-D points (X, Y, Z) on the plane at depth Z (metres)."""
    n = normalize_points(points_px, cam)
    return np.column_stack([n[:, 0] * Z, n[:, 1] * Z, np.full(len(n), Z)])


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _geometry(points_px: np.ndarray, cam: CameraModel, distance_m: float, distance_type: str, mode: str) -> dict:
    """Pure geometric measurement (no uncertainty). Lengths in metres."""
    n = normalize_points(points_px, cam)
    Z = depth_from_distance(n, distance_m, distance_type)
    P = np.column_stack([n * Z, np.full(len(n), Z)])
    if mode == "line":
        return {"Z": Z, "P": P, "length": _dist(P[0], P[1])}
    tl, tr, br, bl = P
    top, bottom, left, right = _dist(tl, tr), _dist(bl, br), _dist(tl, bl), _dist(tr, br)
    xy = P[:, :2]
    area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))
    return {
        "Z": Z, "P": P,
        "width": (top + bottom) / 2, "height": (left + right) / 2,
        "edges": {"top": top, "bottom": bottom, "left": left, "right": right},
        "area": float(area),
    }


def measure(
    points_px,
    cam: CameraModel,
    distance_m: float,
    mode: str = "rect",
    distance_type: str = "depth",
    sigma_distance_m: float = 0.01,
    sigma_px: float = 2.0,
    mc_samples: int = 400,
    seed: int = 0,
) -> dict:
    """
    Measure an object.

    points_px : mode "rect" -> 4 points in order TL, TR, BR, BL
                mode "line" -> 2 points (end points of one dimension)
    distance_m: camera-to-object distance in metres (see module docstring)
    sigma_*   : assumed 1-sigma uncertainty of the tape measure and of each click,
                propagated by Monte-Carlo to give +/- bounds on the result.
    Returns a JSON-serialisable dict, lengths in centimetres.
    """
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    need = 4 if mode == "rect" else 2
    if mode not in ("rect", "line"):
        raise ValueError("mode must be 'rect' or 'line'")
    if len(pts) != need:
        raise ValueError(f"mode '{mode}' needs exactly {need} points, got {len(pts)}")
    if distance_m <= 0:
        raise ValueError("distance must be positive")

    g = _geometry(pts, cam, distance_m, distance_type, mode)

    # Monte-Carlo uncertainty propagation (click noise + distance noise)
    rng = np.random.default_rng(seed)
    keys = ["length"] if mode == "line" else ["width", "height"]
    samples = {k: [] for k in keys}
    for _ in range(mc_samples):
        p = pts + rng.normal(0, sigma_px, pts.shape)
        d = max(1e-6, distance_m + rng.normal(0, sigma_distance_m))
        gs = _geometry(p, cam, d, distance_type, mode)
        for k in keys:
            samples[k].append(gs[k])

    # Plain pinhole formula (no distortion) for comparison / the report
    f = cam.f_mean
    out = {
        "mode": mode,
        "distance_m": distance_m,
        "distance_type": distance_type,
        "depth_Z_m": g["Z"],
        "focal_length_px": {"fx": float(cam.K[0, 0]), "fy": float(cam.K[1, 1]), "mean": f},
        "principal_point_px": [float(cam.K[0, 2]), float(cam.K[1, 2])],
        "points_px": pts.tolist(),
        "points_3d_m": g["P"].tolist(),
        "assumed_sigma": {"distance_m": sigma_distance_m, "click_px": sigma_px},
    }
    if mode == "line":
        px_len = _dist(pts[0], pts[1])
        out.update({
            "length_cm": g["length"] * 100,
            "length_sigma_cm": float(np.std(samples["length"]) * 100),
            "pixel_length": px_len,
            "simple_pinhole_cm": g["Z"] * px_len / f * 100,
        })
    else:
        px_w = (_dist(pts[0], pts[1]) + _dist(pts[3], pts[2])) / 2
        px_h = (_dist(pts[0], pts[3]) + _dist(pts[1], pts[2])) / 2
        out.update({
            "width_cm": g["width"] * 100,
            "height_cm": g["height"] * 100,
            "width_sigma_cm": float(np.std(samples["width"]) * 100),
            "height_sigma_cm": float(np.std(samples["height"]) * 100),
            "edges_cm": {k: v * 100 for k, v in g["edges"].items()},
            "area_cm2": g["area"] * 1e4,
            "pixel_width": px_w,
            "pixel_height": px_h,
            "simple_pinhole_cm": {"width": g["Z"] * px_w / f * 100, "height": g["Z"] * px_h / f * 100},
            # How far the quad is from a rectangle: large values mean the object
            # is tilted w.r.t. the sensor and the fronto-parallel assumption is weak.
            "edge_mismatch_pct": {
                "width": abs(g["edges"]["top"] - g["edges"]["bottom"]) / g["width"] * 100,
                "height": abs(g["edges"]["left"] - g["edges"]["right"]) / g["height"] * 100,
            },
        })
    return out


def project(points_3d_m, cam: CameraModel) -> np.ndarray:
    """Forward model: 3-D camera-frame points (m) -> distorted pixel coordinates."""
    P = np.asarray(points_3d_m, dtype=np.float64).reshape(-1, 1, 3)
    uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), cam.K, cam.dist)
    return uv.reshape(-1, 2)
