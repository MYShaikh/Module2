"""
README - scripts/step1_calibrate.py   (Assignment Step 1: camera calibration)
============================================================================
Calibrates a smartphone camera with OpenCV from photos of a printed checkerboard.

Before running
  1. Print a board:  python scripts/make_checkerboard.py   (10x7 squares, 25 mm)
     Measure the printed square with a ruler.
  2. With the phone's MAIN (1x) camera, at the SAME resolution and orientation you
     will use for measuring, take 15-25 sharp photos of the board:
       - different distances, tilts (up to ~45 deg) and positions in the frame,
         including near the corners of the image (constrains distortion);
       - the whole board visible in every photo; avoid glare and motion blur;
       - do not use zoom, portrait mode, or "ultra wide".
  3. Copy the photos into one folder (e.g. data/calib_images/).

Usage (from the repo root)
    python scripts/step1_calibrate.py --images data/calib_images --cols 9 --rows 6 --square-mm 25

    --images     folder, glob ("data/calib/*.jpg") or list of files
    --cols/rows  number of INNER corners of the board (squares - 1)
    --square-mm  measured side of one square in mm
    --out        output JSON (default data/calibration.json)
    --vis-dir    where to write corner-detection and undistortion previews
    --fix-k3     fix the 6th-order radial term (use if you have < 10 good photos)

Output
  data/calibration.json  ->  camera matrix K, distortion, RMS reprojection error,
  per-image errors, field of view. A good phone calibration has RMS < ~1 px.
  Images with a per-view error much larger than the rest should be removed and
  the calibration re-run.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvcore import calibration  # noqa: E402
from cvcore.imageio import load_image  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic", ".webp"}


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            files += sorted(f for f in pp.iterdir() if f.suffix.lower() in EXTS)
        else:
            files += sorted(Path(f) for f in glob.glob(p))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--out", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--vis-dir", default=str(ROOT / "data" / "calib_output"))
    ap.add_argument("--fix-k3", action="store_true")
    a = ap.parse_args()

    files = collect(a.images)
    if not files:
        sys.exit("No images found.")
    print(f"Found {len(files)} images. Pattern {a.cols}x{a.rows} inner corners, square {a.square_mm} mm.")

    images = ((f.name, load_image(f)) for f in files)
    cache: dict[str, tuple[np.ndarray, float]] = {}
    by_name = {f.name: f for f in files}

    def keep(name_img):  # keep a small copy of each photo for the previews (saves RAM)
        for name, img in name_img:
            s = min(1.0, 900 / max(img.shape[:2]))
            cache[name] = (cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s)
            yield name, img

    def progress(i, name, found):
        print(f"  [{i+1:2d}/{len(files)}] {name:<32} {'corners found' if found else 'NOT FOUND'}")

    res, corners = calibration.calibrate(keep(images), (a.cols, a.rows), a.square_mm,
                                         fix_k3=a.fix_k3, progress=progress)
    res.save(a.out)

    vis = Path(a.vis_dir)
    vis.mkdir(parents=True, exist_ok=True)
    for name, c in corners.items():
        small, s = cache[name]
        cv2.imwrite(str(vis / f"corners_{Path(name).stem}.jpg"),
                    calibration.draw_corners(small, (a.cols, a.rows), c * s))
    first = load_image(by_name[res.used_images[0]])
    cv2.imwrite(str(vis / "undistort_preview.jpg"),
                calibration.undistort_preview(first, res.camera_matrix, res.dist_coeffs))

    fovx, fovy = res.fov_deg()
    np.set_printoptions(suppress=True, precision=3)
    print("\n================ CALIBRATION RESULT ================")
    print(f"Images used        : {len(res.used_images)} / {len(files)}")
    for r in res.rejected_images:
        print(f"  rejected         : {r}")
    print(f"Image size         : {res.image_width} x {res.image_height}")
    print(f"Camera matrix K    :\n{res.camera_matrix}")
    print(f"Distortion         : {res.dist_coeffs}")
    print(f"fx, fy (px)        : {res.fx:.2f}, {res.fy:.2f}")
    print(f"cx, cy (px)        : {res.cx:.2f}, {res.cy:.2f}")
    print(f"FoV  (h x v)       : {fovx:.1f} deg x {fovy:.1f} deg")
    print(f"RMS reproj. error  : {res.rms:.3f} px")
    worst = sorted(zip(res.per_view_errors, res.used_images), reverse=True)[:3]
    print("Worst views        : " + ", ".join(f"{n} ({e:.2f}px)" for e, n in worst))
    print(f"\nSaved {a.out}\nPreviews in {vis}")


if __name__ == "__main__":
    main()
