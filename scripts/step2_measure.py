"""
README - scripts/step2_measure.py   (Assignment Step 2: real-world 2D dimensions)
================================================================================
Measures the real width/height (or a single length) of a flat object face from
ONE photo, using the calibrated camera (Step 1) and the perspective projection
equations:

    u = fx*X/Z + cx ,  v = fy*Y/Z + cy      =>      X = Z*(u-cx)/fx ,  Y = Z*(v-cy)/fy

Pixels are first undistorted with the lens model from calibration. The object
face is assumed parallel to the sensor at the measured distance Z (keep the
phone square to the object; a level/tripod helps).

Usage (from the repo root)
  Interactive - click the corners in a window (needs a desktop, not a server):
    python scripts/step2_measure.py --image data/measure/box.jpg --distance 2.50

  Non-interactive - give pixel coordinates (e.g. read off in any image viewer):
    python scripts/step2_measure.py --image box.jpg --distance 2.5 \
        --points "1510,1210;2380,1205;2385,1830;1508,1838"

  Options
    --calib           calibration JSON from Step 1 (default data/calibration.json)
    --mode rect|line  rect: click 4 corners TL, TR, BR, BL -> width & height
                      line: click 2 end points            -> one length
    --distance        camera-to-object distance in metres (> 2 m for the assignment)
    --distance-type   depth (default): measured perpendicular to the object plane
                      range: measured from the lens straight to the object's centre
    --true-cm         ground-truth value(s) from a ruler, e.g. "21.0,29.7"; with
    --log CSV         append the measurement(s) to the Step 3 validation CSV
    --object NAME     object name stored in the log

Interactive keys:  left click = add point   u = undo   r = reset
                   Enter/Space = accept      q/Esc = quit
A magnifier window ("zoom") shows the area under the mouse at full resolution
so you can click exactly on the object's corners.

Output: printed dimensions with +/- uncertainty, and an annotated image
data/measure_output/<image>_measured.jpg.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvcore import measurement, validation  # noqa: E402
from cvcore.imageio import load_image  # noqa: E402


# --------------------------------------------------------------------------- #
# Interactive point picker (OpenCV HighGUI)
# --------------------------------------------------------------------------- #
def pick_points(img: np.ndarray, n: int, labels: list[str]) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, 1300 / w, 850 / h)  # fit the photo on screen
    disp_base = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    pts: list[tuple[float, float]] = []
    mouse = [0, 0]

    def redraw():
        d = disp_base.copy()
        for i, (x, y) in enumerate(pts):
            p = (int(x * s), int(y * s))
            cv2.circle(d, p, 5, (0, 0, 255), -1)
            cv2.putText(d, labels[i], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts) > 1:
            poly = np.array([(int(x * s), int(y * s)) for x, y in pts])
            cv2.polylines(d, [poly], len(pts) == n and n == 4, (0, 255, 0), 1)
        msg = f"click {labels[len(pts)]}" if len(pts) < n else "Enter = accept, u = undo"
        cv2.putText(d, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("measure", d)

    def zoom():
        x, y = int(mouse[0] / s), int(mouse[1] / s)
        r = 40
        x0, y0 = max(0, x - r), max(0, y - r)
        crop = img[y0:y0 + 2 * r, x0:x0 + 2 * r]
        if crop.size:
            z = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
            c = ((x - x0) * 6 + 3, (y - y0) * 6 + 3)
            cv2.drawMarker(z, c, (0, 0, 255), cv2.MARKER_CROSS, 30, 1)
            cv2.imshow("zoom", z)

    def on_mouse(ev, x, y, *_):
        mouse[:] = [x, y]
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x / s, y / s))
            redraw()
        zoom()

    cv2.namedWindow("measure", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("zoom", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("measure", on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("q"), 27):
            cv2.destroyAllWindows()
            sys.exit("Cancelled.")
        if k == ord("u") and pts:
            pts.pop(); redraw()
        if k == ord("r"):
            pts.clear(); redraw()
        if k in (13, 10, 32) and len(pts) == n:
            break
    cv2.destroyAllWindows()
    return np.array(pts)


def annotate(img, pts, res, mode) -> np.ndarray:
    vis = img.copy()
    t = max(2, int(max(img.shape[:2]) / 600))
    P = pts.astype(int)
    if mode == "rect":
        cv2.polylines(vis, [P], True, (0, 255, 0), t)
        txt = [f"W = {res['width_cm']:.2f} cm", f"H = {res['height_cm']:.2f} cm"]
    else:
        cv2.line(vis, tuple(P[0]), tuple(P[1]), (0, 255, 0), t)
        txt = [f"L = {res['length_cm']:.2f} cm"]
    txt.append(f"Z = {res['depth_Z_m']:.3f} m")
    for p in P:
        cv2.circle(vis, tuple(p), 3 * t, (0, 0, 255), -1)
    x, y = P[:, 0].min(), max(P[:, 1].min() - 20 * t * len(txt), 30 * t)
    for i, line in enumerate(txt):
        cv2.putText(vis, line, (int(x), int(y + i * 16 * t)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (0, 0, 0), 3 * t)
        cv2.putText(vis, line, (int(x), int(y + i * 16 * t)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (0, 255, 255), t)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--distance", type=float, required=True, help="metres")
    ap.add_argument("--calib", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--mode", choices=["rect", "line"], default="rect")
    ap.add_argument("--distance-type", choices=["depth", "range"], default="depth")
    ap.add_argument("--points", help='"x1,y1;x2,y2;..." in full-resolution pixels')
    ap.add_argument("--sigma-distance", type=float, default=0.01, help="tape uncertainty (m)")
    ap.add_argument("--sigma-px", type=float, default=2.0, help="click uncertainty (px)")
    ap.add_argument("--true-cm", help="ground truth, e.g. '21.0,29.7' (rect) or '30' (line)")
    ap.add_argument("--object", default="")
    ap.add_argument("--log", help="validation CSV to append to (Step 3)")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "measure_output"))
    a = ap.parse_args()

    calib = json.loads(Path(a.calib).read_text())
    img = load_image(a.image)
    h, w = img.shape[:2]
    cam, note = measurement.CameraModel.from_dict(calib).for_image(w, h)
    if note:
        print("Note:", note)

    n = 4 if a.mode == "rect" else 2
    labels = ["TL", "TR", "BR", "BL"] if a.mode == "rect" else ["P1", "P2"]
    pts = np.array(validation.parse_points(a.points)) if a.points else pick_points(img, n, labels)

    r = measurement.measure(pts, cam, a.distance, a.mode, a.distance_type, a.sigma_distance, a.sigma_px)

    print("\n================ MEASUREMENT ================")
    print(f"Image            : {a.image} ({w}x{h})")
    print(f"Distance         : {a.distance:.3f} m ({a.distance_type}) -> depth Z = {r['depth_Z_m']:.3f} m")
    print(f"Focal length     : fx={r['focal_length_px']['fx']:.1f}, fy={r['focal_length_px']['fy']:.1f} px")
    print(f"Points (px)      : {np.round(pts, 1).tolist()}")
    if a.mode == "rect":
        print(f"Width            : {r['width_cm']:.2f} cm  (+/- {r['width_sigma_cm']:.2f})")
        print(f"Height           : {r['height_cm']:.2f} cm  (+/- {r['height_sigma_cm']:.2f})")
        e = r["edges_cm"]
        print(f"Edges top/bottom : {e['top']:.2f} / {e['bottom']:.2f} cm   left/right: {e['left']:.2f} / {e['right']:.2f} cm")
        mm = r["edge_mismatch_pct"]
        if max(mm.values()) > 3:
            print(f"WARNING: opposite edges differ by {max(mm.values()):.1f}% -> object is probably tilted "
                  "relative to the camera; re-shoot square-on.")
        values = [("width", r["width_cm"]), ("height", r["height_cm"])]
    else:
        print(f"Length           : {r['length_cm']:.2f} cm  (+/- {r['length_sigma_cm']:.2f})")
        values = [("length", r["length_cm"])]

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vis_path = out / f"{Path(a.image).stem}_measured.jpg"
    cv2.imwrite(str(vis_path), annotate(img, pts, r, a.mode))
    print(f"Annotated image  : {vis_path}")

    if a.log:
        if not a.true_cm:
            sys.exit("--log needs --true-cm (ground truth from a ruler).")
        truths = [float(v) for v in a.true_cm.split(",")]
        if len(truths) != len(values):
            sys.exit(f"--true-cm needs {len(values)} value(s) for mode {a.mode}")
        log = Path(a.log)
        new = not log.exists()
        start = 1
        if not new:
            start = sum(1 for _ in open(log)) if log.stat().st_size else 1
        with open(log, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=validation.FIELDS)
            if new:
                wr.writeheader()
            for i, ((dim, meas), tru) in enumerate(zip(values, truths)):
                wr.writerow({"id": start + i, "object": a.object, "dimension": dim, "distance_m": a.distance,
                             "true_cm": tru, "measured_cm": round(meas, 3), "image": Path(a.image).name,
                             "points": ";".join(f"{x:.2f},{y:.2f}" for x, y in pts), "mode": a.mode,
                             "notes": a.distance_type})
                print(f"Logged {dim}: measured {meas:.2f} cm vs true {tru:.2f} cm "
                      f"(error {meas - tru:+.2f} cm, {(meas - tru) / tru * 100:+.2f}%)")


if __name__ == "__main__":
    main()
