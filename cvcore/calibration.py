"""
Step 1 - Camera calibration with OpenCV (Zhang's method).

Pipeline
--------
1. Photograph a printed checkerboard ~15-25 times with the smartphone, from
   different angles/positions, with the board filling a good part of the frame.
2. For each photo detect the inner corners (cv2.findChessboardCornersSB, with a
   classic findChessboardCorners fallback) and refine them to sub-pixel accuracy.
3. The board's corner coordinates in its own plane are known exactly
   (multiples of the measured square size, Z=0), so cv2.calibrateCamera solves
   for the intrinsic matrix K, the lens distortion coefficients and one pose
   (R, t) per photo by minimising the reprojection error.

Output (saved as JSON)
----------------------
    K = [[fx, 0, cx],
         [0, fy, cy],
         [0,  0,  1]]          (pixels)
    dist = [k1, k2, p1, p2, k3]
    rms reprojection error, per-view errors, image size, field of view.

Important: K is only valid for the resolution / orientation the calibration
photos were taken at. Take measurement photos with the same camera, same lens
(1x main camera), same resolution and same orientation, and keep auto-focus
from changing much (focus distance slightly changes the effective focal length).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


# --------------------------------------------------------------------------- #
# Corner detection
# --------------------------------------------------------------------------- #
def board_object_points(pattern_size: tuple[int, int], square_size_mm: float) -> np.ndarray:
    """3-D coordinates (mm) of the inner corners in the board's own frame (Z = 0)."""
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)
    return objp


def find_corners(gray: np.ndarray, pattern_size: tuple[int, int], detect_max_dim: int = 1600):
    """
    Find checkerboard inner corners with sub-pixel accuracy.

    Phone photos are 12+ MP, which makes detection slow, so detection runs on a
    downscaled copy and the corners are then refined on the full-resolution image.
    Returns an (N,1,2) float32 array in full-resolution pixels, or None.
    """
    h, w = gray.shape[:2]
    scale = min(1.0, detect_max_dim / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray

    found, corners = False, None
    try:  # sector-based detector: more robust to blur / uneven lighting
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(small, pattern_size, flags=flags)
    except cv2.error:
        found = False
    if not found:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FILTER_QUADS
        found, corners = cv2.findChessboardCorners(small, pattern_size, flags=flags)
    if not found or corners is None:
        return None

    corners = (corners.reshape(-1, 1, 2) / scale).astype(np.float32)

    # Sub-pixel window: must stay well inside one square, so derive it from the
    # median spacing between neighbouring corners (in full-res pixels).
    cols = pattern_size[0]
    pts = corners.reshape(-1, 2)
    d = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    d = d[(np.arange(1, len(pts)) % cols) != 0]  # skip row wraps
    half_win = int(np.clip(np.median(d) * 0.3, 3, 25))
    cv2.cornerSubPix(gray, corners, (half_win, half_win), (-1, -1), SUBPIX_CRITERIA)
    return corners


# --------------------------------------------------------------------------- #
# Calibration result container
# --------------------------------------------------------------------------- #
@dataclass
class CalibrationResult:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_width: int
    image_height: int
    rms: float
    per_view_errors: list[float]
    used_images: list[str]
    rejected_images: list[str]
    pattern_size: tuple[int, int]
    square_size_mm: float
    rvecs: list = field(default_factory=list, repr=False)
    tvecs: list = field(default_factory=list, repr=False)
    std_intrinsics: list[float] | None = None
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    # ---- derived quantities ------------------------------------------------
    @property
    def fx(self) -> float:
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.camera_matrix[1, 2])

    def fov_deg(self) -> tuple[float, float]:
        """Horizontal and vertical field of view in degrees."""
        fovx = 2 * math.degrees(math.atan(self.image_width / (2 * self.fx)))
        fovy = 2 * math.degrees(math.atan(self.image_height / (2 * self.fy)))
        return fovx, fovy

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        fovx, fovy = self.fov_deg()
        d = {
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.ravel().tolist(),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "fov_x_deg": fovx, "fov_y_deg": fovy,
            "rms_reprojection_error_px": self.rms,
            "mean_per_view_error_px": float(np.mean(self.per_view_errors)) if self.per_view_errors else None,
            "per_view_errors_px": self.per_view_errors,
            "used_images": self.used_images,
            "rejected_images": self.rejected_images,
            "pattern_size_inner_corners": list(self.pattern_size),
            "square_size_mm": self.square_size_mm,
            "created": self.created,
        }
        if self.std_intrinsics is not None:
            names = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
            d["std_deviation"] = {n: float(v) for n, v in zip(names, self.std_intrinsics)}
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


def load_calibration(path: str | Path) -> dict:
    """Load a calibration JSON written by CalibrationResult.save()."""
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def calibrate(
    images: Iterable[tuple[str, np.ndarray]],
    pattern_size: tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
    fix_k3: bool = False,
    min_views: int = 5,
    progress=None,
) -> tuple[CalibrationResult, dict]:
    """
    Calibrate from (name, BGR image) pairs.

    pattern_size  : number of INNER corners (columns, rows), e.g. (9, 6) for a
                    board with 10 x 7 squares.
    square_size_mm: measured side of one printed square (measure the print!).
    Returns (CalibrationResult, {name: corners}) - corners are kept for drawing.
    """
    objp = board_object_points(pattern_size, square_size_mm)
    obj_points, img_points, used, rejected = [], [], [], []
    corners_by_name: dict[str, np.ndarray] = {}
    size = None

    for i, (name, img) in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        h, w = gray.shape[:2]
        if size is None:
            size = (w, h)
        elif (w, h) != size:
            rejected.append(f"{name} (size {w}x{h} differs from {size[0]}x{size[1]})")
            continue
        corners = find_corners(gray, pattern_size)
        if corners is None:
            rejected.append(f"{name} (board not found)")
        else:
            obj_points.append(objp)
            img_points.append(corners)
            used.append(name)
            corners_by_name[name] = corners
        if progress:
            progress(i, name, corners is not None)

    if len(used) < min_views:
        raise ValueError(
            f"Only {len(used)} usable checkerboard views (need >= {min_views}). "
            f"Check the inner-corner count (cols x rows) and photo quality. Rejected: {rejected}"
        )

    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, rvecs, tvecs, std_in, _std_ex, per_view = cv2.calibrateCameraExtended(
        obj_points, img_points, size, None, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7),
    )

    result = CalibrationResult(
        camera_matrix=K,
        dist_coeffs=dist.ravel(),
        image_width=size[0],
        image_height=size[1],
        rms=float(rms),
        per_view_errors=[float(e) for e in per_view.ravel()],
        used_images=used,
        rejected_images=rejected,
        pattern_size=tuple(pattern_size),
        square_size_mm=float(square_size_mm),
        rvecs=[r.ravel().tolist() for r in rvecs],
        tvecs=[t.ravel().tolist() for t in tvecs],
        std_intrinsics=[float(v) for v in std_in.ravel()[:9]],
    )
    return result, corners_by_name


# --------------------------------------------------------------------------- #
# Visual helpers
# --------------------------------------------------------------------------- #
def draw_corners(img: np.ndarray, pattern_size: Sequence[int], corners: np.ndarray, max_dim: int = 900) -> np.ndarray:
    """Return a downscaled copy of img with the detected corners drawn."""
    h, w = img.shape[:2]
    s = min(1.0, max_dim / max(h, w))
    vis = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    cv2.drawChessboardCorners(vis, tuple(pattern_size), (corners * s).astype(np.float32), True)
    return vis


def undistort_preview(img: np.ndarray, K: np.ndarray, dist: np.ndarray, max_dim: int = 900) -> np.ndarray:
    """Side-by-side original | undistorted, downscaled for display."""
    h, w = img.shape[:2]
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0)
    und = cv2.undistort(img, K, dist, None, newK)
    both = np.hstack([img, und])
    s = min(1.0, (2 * max_dim) / both.shape[1])
    if s < 1:
        both = cv2.resize(both, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.putText(both, "original", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
    cv2.putText(both, "undistorted", (both.shape[1] // 2 + 15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
    return both
