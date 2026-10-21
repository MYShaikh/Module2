"""
README - tests/test_synthetic.py
================================
End-to-end self-test of the whole pipeline on SYNTHETIC images with a known
ground-truth camera. It proves the code is correct before you use real photos.

What it does
  1. Picks a "true" phone-like camera (K, lens distortion).
  2. Renders 18 views of a 9x6-inner-corner checkerboard from random poses,
     including the lens distortion  ->  runs Step 1 (cvcore.calibration).
     Checks that the recovered fx, fy, cx, cy are within 1% of the truth.
  3. Places 20 rectangular "objects" of known size 2.5-4 m in front of the
     camera, projects their corners with the TRUE camera, adds 1 px click
     noise, then runs Step 2 (cvcore.measurement) with the ESTIMATED camera.
  4. Runs Step 3 (cvcore.validation) on those 20 measurements.
  5. Checks the two-camera theory equations (cvcore.stereo_theory).

Run (from the repo root):
    python tests/test_synthetic.py            # prints a report, exit code 0 = pass
    python tests/test_synthetic.py --save-sample
        also writes data/samples/synthetic_validation.csv and the synthetic
        checkerboard images to data/samples/synthetic_calib/ (for trying the
        web app without a phone). These are NOT valid assignment data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvcore import calibration, measurement, stereo_theory, validation  # noqa: E402

W, H = 1600, 1200
K_TRUE = np.array([[1280.0, 0, 805.0], [0, 1284.0, 596.0], [0, 0, 1]])
DIST_TRUE = np.array([0.09, -0.21, 0.0008, -0.0006, 0.08])
PATTERN = (9, 6)
SQUARE_MM = 25.0


def render_board(px_per_mm: float = 4.0):
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    margin = SQUARE_MM  # white border of one square
    wmm, hmm = cols * SQUARE_MM + 2 * margin, rows * SQUARE_MM + 2 * margin
    img = np.full((int(hmm * px_per_mm), int(wmm * px_per_mm)), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0 = int((margin + c * SQUARE_MM) * px_per_mm)
                y0 = int((margin + r * SQUARE_MM) * px_per_mm)
                s = int(SQUARE_MM * px_per_mm)
                img[y0:y0 + s, x0:x0 + s] = 0
    # board-pixel -> board-mm (origin at first INNER corner, which is one square
    # inside the first black square's top-left)
    S = np.array([[1 / px_per_mm, 0, -(margin + SQUARE_MM)],
                  [0, 1 / px_per_mm, -(margin + SQUARE_MM)],
                  [0, 0, 1]])
    return img, S


def distortion_maps():
    """For each DISTORTED output pixel, where is it in the ideal (undistorted) image?"""
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    ideal = cv2.undistortPoints(pts, K_TRUE, DIST_TRUE, P=K_TRUE).reshape(H, W, 2)
    return ideal[..., 0].astype(np.float32), ideal[..., 1].astype(np.float32)


def synth_views(n=18, seed=1):
    rng = np.random.default_rng(seed)
    board, S = render_board()
    mx, my = distortion_maps()
    views = []
    while len(views) < n:
        rvec = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.3, 0.3)])
        R, _ = cv2.Rodrigues(rvec)
        z = rng.uniform(380, 650)
        center = np.array([4 * SQUARE_MM, 2.5 * SQUARE_MM, 0])
        t = np.array([rng.uniform(-90, 90), rng.uniform(-70, 70), z]) - R @ center
        Hb = K_TRUE @ np.column_stack([R[:, 0], R[:, 1], t])     # board mm -> ideal px
        ideal = cv2.warpPerspective(board, Hb @ S, (W, H), flags=cv2.INTER_LINEAR, borderValue=128)
        img = cv2.remap(ideal, mx, my, cv2.INTER_LINEAR, borderValue=128)
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        # keep only views where the whole board is inside the frame
        objp = calibration.board_object_points(PATTERN, SQUARE_MM)
        uv, _ = cv2.projectPoints(objp, rvec, t, K_TRUE, DIST_TRUE)
        uv = uv.reshape(-1, 2)
        if uv.min() < 40 or uv[:, 0].max() > W - 40 or uv[:, 1].max() > H - 40:
            continue
        views.append((f"synthetic_{len(views)+1:02d}.png", cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)))
    return views


OBJECTS = [  # (name, width_cm, height_cm) - typical everyday objects
    ("A4 paper", 21.0, 29.7), ("Laptop", 31.2, 22.1), ("Book", 15.5, 23.5), ("Door sign", 30.0, 10.0),
    ("Poster", 45.0, 60.0), ("Monitor", 53.1, 31.5), ("Cereal box", 19.3, 28.5), ("Picture frame", 25.4, 20.3),
    ("Whiteboard", 90.0, 60.0), ("Tablet", 17.9, 24.8),
]


def synth_measurements(cam_est: measurement.CameraModel, seed=3):
    rng = np.random.default_rng(seed)
    true_cam = measurement.CameraModel(K_TRUE, DIST_TRUE, W, H)
    recs = []
    for i, (name, wcm, hcm) in enumerate(OBJECTS):
        Z = rng.uniform(2.2, 4.0)
        cx, cy = rng.uniform(-0.25, 0.25) * Z, rng.uniform(-0.2, 0.2) * Z
        w, h = wcm / 100, hcm / 100
        P = np.array([[cx - w / 2, cy - h / 2, Z], [cx + w / 2, cy - h / 2, Z],
                      [cx + w / 2, cy + h / 2, Z], [cx - w / 2, cy + h / 2, Z]])
        uv = measurement.project(P, true_cam) + rng.normal(0, 1.0, (4, 2))  # click noise
        Z_meas = Z + rng.normal(0, 0.005)                                  # tape noise (5 mm)
        r = measurement.measure(uv, cam_est, Z_meas, mode="rect", mc_samples=50)
        for dim, true_v, meas_v in (("width", wcm, r["width_cm"]), ("height", hcm, r["height_cm"])):
            recs.append({"object": name, "dimension": dim, "distance_m": round(Z_meas, 3),
                         "true_cm": true_v, "measured_cm": round(meas_v, 3), "mode": "rect",
                         "points": uv.tolist(), "image": f"synthetic_object_{i+1:02d}",
                         "notes": "SYNTHETIC - replace with real data"})
    for i, rec in enumerate(recs, 1):
        rec["id"] = i
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-sample", action="store_true")
    args = ap.parse_args()
    ok = True

    print("[1] Rendering synthetic checkerboard views ...")
    views = synth_views()
    print(f"    {len(views)} views of {W}x{H}")

    print("[2] Step 1: calibrating ...")
    res, _ = calibration.calibrate(views, PATTERN, SQUARE_MM)
    print(f"    RMS reprojection error: {res.rms:.3f} px  (used {len(res.used_images)}/{len(views)})")
    for name, est, true in (("fx", res.fx, K_TRUE[0, 0]), ("fy", res.fy, K_TRUE[1, 1]),
                            ("cx", res.cx, K_TRUE[0, 2]), ("cy", res.cy, K_TRUE[1, 2])):
        err = abs(est - true) / true * 100
        flag = "OK" if err < 1.0 else "FAIL"
        ok &= err < 1.0
        print(f"    {name}: est {est:9.2f}  true {true:9.2f}  err {err:5.2f}%  {flag}")
    print(f"    dist est {np.round(res.dist_coeffs, 4)}  true {DIST_TRUE}")

    cam = measurement.CameraModel.from_dict(res.to_dict())
    print("[3] Step 2 + 3: 20 synthetic measurements at 2.2-4.0 m ...")
    recs = synth_measurements(cam)
    stats = validation.compute_stats(recs)
    print(validation.format_summary(stats))
    ok &= stats["summary"]["mape_pct"] < 2.0

    print("[4] Theory: two-camera relations ...")
    chk = stereo_theory.verify()["checks"]
    for k, v in chk.items():
        print(f"    {k:<36} {v:.3e}")
    ok &= max(chk.values()) < 1e-6

    if args.save_sample:
        out = ROOT / "data" / "samples"
        (out / "synthetic_calib").mkdir(parents=True, exist_ok=True)
        for name, img in views:
            cv2.imwrite(str(out / "synthetic_calib" / name), img)
        (out / "synthetic_validation.csv").write_text(validation.records_to_csv(recs))
        res.save(out / "synthetic_calibration.json")
        print(f"    sample data written to {out}")

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
