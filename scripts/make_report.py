#!/usr/bin/env python3
"""
README - scripts/make_report.py   (builds the submission PDF)
===========================================================
Assembles the Module 2 report from the experiment's own data:

  data/calibration.json        Step 1 result (K, distortion, RMS, per-view errors)
  data/validation.csv          Step 3 log (20 measurements, with the clicked points)
  docs/theory.md               typed derivation for the Theory question
  --photos DIR                 the original phone photos (calibration + measurement)

It draws the figures (detected corners, undistortion, every measured object with
its clicked outline, error plots), writes docs/report/report.html and prints it
to PDF with headless Chrome or Edge (MathJax renders the equations).

Usage (from the repo root)
    python scripts/make_report.py [--photos data/chessimages] \
        --name "Your Name" --panther-id 000000000 --phone "Google Pixel 10"

Output: docs/Module2_Report.pdf  (and docs/report/ with the HTML and figures)
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvcore import calibration, measurement, stereo_theory, validation  # noqa: E402
from cvcore.imageio import load_image  # noqa: E402

OUT_DIR = ROOT / "docs" / "report"
ASSETS = OUT_DIR / "assets"
INK, ACCENT, RED = "#1d2b3a", "#0f7c7a", "#c2362b"

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "msedge",
]


def esc(s) -> str:
    return html.escape(str(s))


def save_jpg(img, name: str, max_dim: int = 1400, q: int = 85) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_dim / max(h, w))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(ASSETS / name), img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return f"assets/{name}"


def parse_points(s) -> np.ndarray:
    """'u,v;u,v;...' (CSV text) or an already-parsed list of [u, v] pairs -> (N, 2) array."""
    if isinstance(s, str):
        s = [p.split(",") for p in s.split(";")]
    return np.asarray(s, dtype=np.float64).reshape(-1, 2)


def fmt(v, nd=2, sign=False) -> str:
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def calibration_figures(calib: dict, photos: Path) -> dict:
    """Detected corners + undistortion on one calibration photo, per-view error bars."""
    out = {}
    pattern = tuple(calib["pattern_size_inner_corners"])
    for name in calib["used_images"]:
        p = photos / name
        if not p.exists():
            continue
        img = load_image(p)
        corners = calibration.find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pattern)
        if corners is None:
            continue
        # crop to the board so the drawn corners are visible at print size
        c = corners.reshape(-1, 2)
        (x0, y0), (x1, y1) = c.min(0), c.max(0)
        pad = 0.45 * max(x1 - x0, y1 - y0)
        H, W = img.shape[:2]
        a, b = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        crop = img[b:int(min(H, y1 + pad)), a:int(min(W, x1 + pad))].copy()
        out["corners"] = save_jpg(calibration.draw_corners(crop, pattern, corners - [a, b], 650), "calib_corners.jpg")
        K = np.array(calib["camera_matrix"]); d = np.array(calib["dist_coeffs"])
        out["undistort"] = save_jpg(calibration.undistort_preview(img, K, d, 900), "calib_undistort.jpg", 1800)
        out["corners_name"] = name
        break

    errs = calib["per_view_errors_px"]
    fig, ax = plt.subplots(figsize=(6.2, 2.3), dpi=200)
    ax.bar(calib["used_images"], errs, color=ACCENT, width=0.6)
    ax.axhline(calib["rms_reprojection_error_px"], color=RED, lw=1, ls="--",
               label=f"overall RMS {calib['rms_reprojection_error_px']:.2f} px")
    ax.set_ylabel("RMS error (px)")
    ax.set_title("Reprojection error of each calibration photo", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "calib_errors.png"); plt.close(fig)
    out["errors"] = "assets/calib_errors.png"
    return out


def draw_quad(img, pts, color=(43, 54, 194), thick=2, r=4):
    q = pts.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [q], True, color, thick, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(img, (int(round(x)), int(round(y))), r, (0, 215, 255), -1, cv2.LINE_AA)
    return img


def crop_around(img, pts, factor=2.6, min_side=260):
    """Square crop centred on the clicked outline, `factor` times its size."""
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    side = max(min_side, factor * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h, w = img.shape[:2]
    a = int(max(0, min(w - side, cx - side / 2))); b = int(max(0, min(h - side, cy - side / 2)))
    return img[b:b + int(side), a:a + int(side)], (a, b)


def measurement_figures(groups: list[dict], photos: Path) -> list[dict]:
    """One cropped tile per measured object, with the clicked outline drawn."""
    tiles = []
    for i, g in enumerate(groups):
        p = photos / g["image"]
        if not p.exists():
            continue
        img = load_image(p)
        pts = g["points"]
        crop, (a, b) = crop_around(img, pts)
        crop = crop.copy()
        s = 420 / crop.shape[1]
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        draw_quad(crop, (pts - [a, b]) * s, thick=2, r=4)
        g["tile"] = save_jpg(crop, f"object_{i + 1:02d}.jpg", 420, 85)
        g["size"] = f"{img.shape[1]}×{img.shape[0]}"
        tiles.append(g)
    return tiles


def full_frame_figure(g: dict, photos: Path) -> str:
    """Whole photo with the object outlined, plus a magnified inset: shows the real scale at > 2 m."""
    img = load_image(photos / g["image"])
    pts = g["points"]
    full = img.copy()
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    pad = 60
    cv2.rectangle(full, (int(x0 - pad), int(y0 - pad)), (int(x1 + pad), int(y1 + pad)), (43, 54, 194), 10)
    s = 900 / full.shape[0]
    full = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    crop, (a, b) = crop_around(img, pts, factor=1.6)
    crop = crop.copy()
    cs = full.shape[0] / crop.shape[0]
    crop = cv2.resize(crop, None, fx=cs, fy=cs, interpolation=cv2.INTER_CUBIC)
    draw_quad(crop, (pts - [a, b]) * cs, thick=3, r=7)
    gap = np.full((full.shape[0], 20, 3), 255, np.uint8)
    return save_jpg(np.hstack([full, gap, crop]), "worked_example.jpg", 1500, 88)


# --------------------------------------------------------------------------- #
# Worked example (Step 2) with every intermediate value
# --------------------------------------------------------------------------- #
def worked_example(calib: dict, g: dict, width: int, height: int) -> dict:
    cam, note = measurement.CameraModel.from_dict(calib).for_image(width, height)
    pts = g["points"]
    raw = np.column_stack([(pts[:, 0] - cam.K[0, 2]) / cam.K[0, 0], (pts[:, 1] - cam.K[1, 2]) / cam.K[1, 1]])
    norm = measurement.normalize_points(pts, cam)
    Z = g["distance_m"]
    P = np.column_stack([norm * Z, np.full(4, Z)])
    d = lambda i, j: float(np.linalg.norm(P[i] - P[j]))  # noqa: E731
    top, right, bottom, left = d(0, 1), d(1, 2), d(3, 2), d(0, 3)
    r = measurement.measure(pts, cam, Z)
    return {"pts": pts, "raw": raw, "norm": norm, "P": P, "Z": Z, "cam": cam, "note": note,
            "top": top, "bottom": bottom, "left": left, "right": right,
            "width": (top + bottom) / 2, "height": (left + right) / 2, "res": r}


def recompute_check(calib: dict, records: list[dict], photos: Path) -> dict:
    """Recompute every logged value from its stored clicks with `calib`.

    Shows that the table does not depend on which calibration run the web app
    held during the session (returns the largest change and the new MAPE)."""
    sizes, diffs, ape = {}, [], []
    for r in records:
        f = r["image"]
        if f not in sizes:
            h, w = load_image(photos / f).shape[:2]
            sizes[f] = (w, h)
        cam, _ = measurement.CameraModel.from_dict(calib).for_image(*sizes[f])
        res = measurement.measure(parse_points(r["points"]), cam, float(r["distance_m"]), r.get("mode") or "rect",
                                  r.get("notes") if r.get("notes") in ("depth", "range") else "depth")
        v = res["width_cm"] if r["dimension"].lower().startswith("w") else res["height_cm"]
        diffs.append(abs(v - float(r["measured_cm"])))
        ape.append(abs(v - float(r["true_cm"])) / float(r["true_cm"]) * 100)
    return {"max_diff_cm": max(diffs), "max_diff_pct": max(d / float(r["measured_cm"]) * 100
                                                           for d, r in zip(diffs, records)),
            "mape_pct": float(np.mean(ape))}


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
CSS = """
@font-face { font-family: Plex; font-weight: 400; src: url("../../webapp/static/vendor/fonts/ibm-plex-sans-latin-400-normal.woff2"); }
@font-face { font-family: Plex; font-weight: 500; src: url("../../webapp/static/vendor/fonts/ibm-plex-sans-latin-500-normal.woff2"); }
@font-face { font-family: Plex; font-weight: 600; src: url("../../webapp/static/vendor/fonts/ibm-plex-sans-latin-600-normal.woff2"); }
@font-face { font-family: PlexSerif; font-weight: 400; src: url("../../webapp/static/vendor/fonts/ibm-plex-serif-latin-400-normal.woff2"); }
@font-face { font-family: PlexSerif; font-weight: 600; src: url("../../webapp/static/vendor/fonts/ibm-plex-serif-latin-600-normal.woff2"); }
@font-face { font-family: PlexSerif; font-style: italic; src: url("../../webapp/static/vendor/fonts/ibm-plex-serif-latin-400-italic.woff2"); }
@page { size: Letter; margin: 18mm 17mm 18mm 17mm;
  @bottom-center { content: "Page " counter(page) " of " counter(pages); font: 8.5pt Plex, sans-serif; color: #6b7682; }
  @bottom-left { content: "CSc 8830 Module 2"; font: 8.5pt Plex, sans-serif; color: #6b7682; } }
@page :first { @bottom-left { content: none; } }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 10.2pt/1.5 PlexSerif, Georgia, serif; color: #1d2b3a; margin: 0; }
h1, h2, h3, h4, th, .label, .meta, figcaption, .kpi { font-family: Plex, sans-serif; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 6pt; font-weight: 600; }
h2 { font-size: 14.5pt; margin: 22pt 0 6pt; font-weight: 600; border-bottom: 1.5px solid #1d2b3a; padding-bottom: 3pt;
     break-after: avoid; }
h3 { font-size: 11.2pt; margin: 14pt 0 4pt; font-weight: 600; color: #0f7c7a; break-after: avoid; }
h4 { font-size: 10.2pt; margin: 10pt 0 3pt; font-weight: 600; break-after: avoid; }
p { margin: 0 0 7pt; }
a { color: #0f7c7a; text-decoration: none; }
code { font: 8.8pt Consolas, "Courier New", monospace; background: #eef2f4; padding: 0 2pt; border-radius: 2px; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 9pt; break-inside: auto; }
th { text-align: left; font-weight: 600; font-size: 8.6pt; color: #4b5866;
     border-bottom: 1.2px solid #1d2b3a; padding: 3pt 5pt; }
td { border-bottom: 0.6px solid #d5dbe0; padding: 2.6pt 5pt; vertical-align: top; }
tr { break-inside: avoid; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; font-family: Plex, sans-serif; }
.neg { color: #c2362b; } .pos { color: #0f6a3a; }
figure { margin: 6pt 0 12pt; break-inside: avoid; }
figure img { display: block; max-width: 100%; margin: 0 auto; border: 0.5px solid #c9d1d7; }
figcaption { font-size: 8.6pt; color: #4b5866; margin-top: 4pt; line-height: 1.4; }
.cover { border-left: 5px solid #0f7c7a; padding: 2pt 0 2pt 14pt; margin: 8pt 0 16pt; }
.meta { font-size: 10pt; color: #33414f; }
.meta td { border: none; padding: 1.5pt 12pt 1.5pt 0; font-size: 10pt; }
.meta td:first-child { color: #6b7682; width: 25%; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7pt; margin: 6pt 0 12pt; break-inside: avoid; }
.kpi { border: 1px solid #d5dbe0; border-top: 3px solid #0f7c7a; padding: 5pt 7pt; }
.kpi b { display: block; font-size: 15pt; font-weight: 600; color: #1d2b3a; }
.kpi span { font-size: 8pt; color: #4b5866; text-transform: uppercase; letter-spacing: .03em; }
.grid5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6pt; }
.grid5 figure { margin: 0 0 6pt; }
.grid5 figcaption { font-size: 7.6pt; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 10pt; }
.note { background: #f1f6f6; border-left: 3px solid #0f7c7a; padding: 6pt 9pt; margin: 6pt 0 10pt; font-size: 9.4pt; break-inside: avoid; }
.pagebreak { break-before: page; }
.mjx { overflow: hidden; }
mjx-container[display="true"] { margin: 6pt 0 !important; display: block; break-inside: avoid; page-break-inside: avoid; }
mjx-container svg path, mjx-container svg use { stroke: none !important; stroke-width: 0 !important; }
#theory h1 { font-size: 14.5pt; border-bottom: 1.5px solid #1d2b3a; padding-bottom: 3pt; margin-top: 0; }
#theory h2 { font-size: 11.2pt; color: #0f7c7a; border: none; margin: 14pt 0 4pt; padding: 0; }
#theory h3 { font-size: 10.2pt; color: #1d2b3a; }
#theory table { font-size: 8.6pt; }
#theory pre { font-size: 8pt; background: #eef2f4; padding: 6pt; white-space: pre-wrap; }
ul, ol { margin: 0 0 7pt; padding-left: 16pt; } li { margin-bottom: 2pt; }
"""


def build_html(a, calib, stats, rows, groups, figs, ex, ex_group, theory_md, checks, rc) -> str:
    S = stats["summary"]
    K = calib["camera_matrix"]; dist = calib["dist_coeffs"]; sd = calib.get("std_deviation", {})
    n_rej = len(calib.get("rejected_images", []))
    n_used = len(calib["used_images"])
    cw, ch = calib["image_width"], calib["image_height"]
    pat = calib["pattern_size_inner_corners"]
    dist_m = rows[0]["distance_m"] if rows else 0
    same_d = all(abs(r["distance_m"] - dist_m) < 1e-9 for r in rows)

    # ---------------- Step 3 table
    trs = []
    for r in rows:
        e, ep = r["error_cm"], r["rel_error_pct"]
        cls = "neg" if e < 0 else "pos"
        trs.append(f"<tr><td class=n>{esc(r['id'])}</td><td>{esc(r['object'])}</td><td>{esc(r['dimension'])}</td>"
                   f"<td class=n>{r['distance_m']:.4f}</td><td class=n>{r['true_cm']:.2f}</td>"
                   f"<td class=n>{r['measured_cm']:.2f}</td><td class='n {cls}'>{e:+.2f}</td>"
                   f"<td class='n {cls}'>{ep:+.2f}</td></tr>")
    table = ("<table><thead><tr><th class=n>#</th><th>Object</th><th>Dimension</th><th class=n>Distance (m)</th>"
             "<th class=n>True (cm)</th><th class=n>Measured (cm)</th><th class=n>Error (cm)</th>"
             "<th class=n>Error (%)</th></tr></thead><tbody>" + "".join(trs) + "</tbody></table>")

    stat_rows = [
        ("Number of measurements", f"{S['n']}"),
        ("Mean error (bias)", f"{S['mean_error_cm']:+.3f} cm &nbsp; (95% CI {S['ci95_mean_error_cm'][0]:+.3f} to {S['ci95_mean_error_cm'][1]:+.3f} cm)"),
        ("Standard deviation of error", f"{S['std_error_cm']:.3f} cm"),
        ("Mean absolute error (MAE)", f"{S['mae_cm']:.3f} cm"),
        ("Root-mean-square error (RMSE)", f"{S['rmse_cm']:.3f} cm"),
        ("Median / maximum absolute error", f"{S['median_abs_error_cm']:.3f} cm / {S['max_abs_error_cm']:.3f} cm"),
        ("Mean absolute percentage error (MAPE)", f"{S['mape_pct']:.2f} %"),
        ("Mean relative error ± std", f"{S['mean_rel_error_pct']:+.2f} % ± {S['std_rel_error_pct']:.2f} %"),
        ("Maximum absolute relative error", f"{S['max_abs_rel_error_pct']:.2f} %"),
        ("Within 1 % / 2 % / 5 % of truth", f"{S['within_1pct']} / {S['within_2pct']} / {S['within_5pct']} of {S['n']}"),
        ("Linear fit measured = a·true + b", f"a = {S['fit_slope']:.4f}, b = {S['fit_intercept_cm']:+.3f} cm, R² = {S['fit_r2']:.4f}"),
        ("Pearson correlation r", f"{S['pearson_r']:.4f}"),
    ]
    stat_table = "<table><tbody>" + "".join(f"<tr><td>{k}</td><td class=n>{v}</td></tr>" for k, v in stat_rows) + "</tbody></table>"

    # bias-removed spread, to separate the systematic and random parts
    rel = np.array([r["rel_error_pct"] for r in rows])

    tiles = "".join(
        f"<figure><img src='{g['tile']}'><figcaption><b>{esc(g['object'])}</b><br>"
        f"W {g['meas_w']:.2f} / {g['true_w']:.2f} cm<br>H {g['meas_h']:.2f} / {g['true_h']:.2f} cm</figcaption></figure>"
        for g in groups if "tile" in g)

    # ---------------- worked example table
    ex_rows = "".join(
        f"<tr><td>{lab}</td><td class=n>{ex['pts'][i, 0]:.2f}</td><td class=n>{ex['pts'][i, 1]:.2f}</td>"
        f"<td class=n>{ex['raw'][i, 0]:+.5f}</td><td class=n>{ex['raw'][i, 1]:+.5f}</td>"
        f"<td class=n>{ex['norm'][i, 0]:+.5f}</td><td class=n>{ex['norm'][i, 1]:+.5f}</td>"
        f"<td class=n>{ex['P'][i, 0] * 100:+.2f}</td><td class=n>{ex['P'][i, 1] * 100:+.2f}</td></tr>"
        for i, lab in enumerate(["TL", "TR", "BR", "BL"]))
    cam = ex["cam"]
    res = ex["res"]

    checks_rows = "".join(f"<tr><td>{esc(desc)}</td><td class=n>{checks[k]:.1e}</td></tr>"
                          for k, desc in [
                              ("transfer_max_px", "Point transfer x₂ from x₁ and Z₁ (max pixel error)"),
                              ("depth_Z2_max_m", "Depth Z₂ predicted by the third row (max error, m)"),
                              ("epipolar_line_dist_max_px", "Distance of x₂ from its epipolar line F x₁ (max px)"),
                              ("F_vs_opencv_8point_frobenius", "Derived F vs. OpenCV 8-point F (Frobenius distance)"),
                              ("triangulation_max_m", "Triangulated P vs. true P (max error, m)"),
                              ("pure_rotation_homography_max_px", "Special case t = 0: homography K₂RK₁⁻¹ (max px)"),
                              ("plane_homography_max_px", "Special case planar scene: plane homography (max px)"),
                          ] if k in checks)

    links = [("GitHub repository", a.repo), ("Live web application", a.live)]
    if a.video:
        links.append(("Demo video", a.video))
    link_rows = "".join(f"<tr><td>{k}</td><td><a href='{esc(v)}'>{esc(v)}</a></td></tr>" for k, v in links)

    dist_txt = (f"{dist_m:.4f} m ({dist_m / 0.3048:.0f} ft)" if same_d else "see table")

    return f"""<!doctype html><html><head><meta charset="utf-8"><title>CSc 8830 Module 2 Report - {esc(a.name)}</title>
<style>{CSS}</style>
<script>window.MathJax = {{ tex: {{ inlineMath: [['$', '$']], displayMath: [['$$', '$$']] }},
  svg: {{ fontCache: 'global' }}, startup: {{ typeset: false }} }};</script>
<script src="../../webapp/static/vendor/tex-svg-full.js"></script>
<script src="../../webapp/static/vendor/marked.min.js"></script>
</head><body>

<div class="cover">
  <div class="meta" style="text-transform:uppercase;letter-spacing:.06em;font-size:8.6pt;color:#0f7c7a;font-weight:600">CSc 8830 Computer Vision · Module 2 Assignment</div>
  <h1>Smartphone camera calibration, single-view measurement and two-camera geometry</h1>
  <table class="meta"><tbody>
    <tr><td>Student</td><td><b>{esc(a.name)}</b></td></tr>
    <tr><td>Panther ID</td><td>{esc(a.panther_id)}</td></tr>
    <tr><td>Camera</td><td>{esc(a.phone)}, main (1×) rear camera, {cw}×{ch} px portrait photos</td></tr>
    <tr><td>Date</td><td>{date.today():%B %d, %Y}</td></tr>
    {link_rows}
  </tbody></table>
</div>

<p><b>Summary.</b> The {esc(a.phone)} camera was calibrated with OpenCV from {n_used} checkerboard photos
(RMS reprojection error {calib['rms_reprojection_error_px']:.2f} px, $f_x = {K[0][0]:.1f}$ px, $f_y = {K[1][1]:.1f}$ px).
A Python script back-projects four clicked corners of an object through the calibrated pinhole model to obtain its
real width and height. In a validation experiment, 20 dimensions of 10 objects photographed from
{dist_txt} were measured with a mean absolute percentage error of <b>{S['mape_pct']:.2f} %</b>
(MAE {S['mae_cm']:.2f} cm, RMSE {S['rmse_cm']:.2f} cm). The errors are mostly a consistent
under-estimate (mean {S['mean_rel_error_pct']:+.1f} %), which points to a scale error rather than random clicking noise;
the likely causes are analysed in Section 3.4. The Theory section derives the relation between the image coordinates
of a point in a static camera and an oblique second camera, and every equation is verified numerically.</p>

<table><thead><tr><th>Assignment part</th><th>Script (in the repository)</th><th>Web app tab</th><th>Report section</th></tr></thead><tbody>
<tr><td>Step 1: camera calibration</td><td><code>scripts/step1_calibrate.py</code></td><td>1 Calibrate</td><td>1</td></tr>
<tr><td>Step 2: real-world 2D dimensions</td><td><code>scripts/step2_measure.py</code></td><td>2 Measure</td><td>2</td></tr>
<tr><td>Step 3: validation, 20 measurements &gt; 2 m</td><td><code>scripts/step3_validate.py</code></td><td>3 Validate</td><td>3</td></tr>
<tr><td>Theory: two-camera relation</td><td><code>cvcore/stereo_theory.py</code>, <code>docs/theory.md</code></td><td>Theory</td><td>4</td></tr>
</tbody></table>
<p class="meta" style="font-size:9pt">The shared computer-vision code is in <code>cvcore/</code>; the command-line scripts and the web
application call the same functions, so both give identical numbers. The demo video is uploaded with this PDF.</p>

<!-- ======================================================================= -->
<h2>1 &nbsp;Step 1: Camera calibration</h2>
<h3>1.1 Procedure</h3>
<ol>
<li>A checkerboard with {pat[0] + 1}×{pat[1] + 1} squares ({pat[0]}×{pat[1]} inner corners) was printed and its square size measured
with a ruler: <b>{calib['square_size_mm']:.2f} mm</b>.</li>
<li>The board was photographed with the main camera of the {esc(a.phone)} from different distances and angles,
in different parts of the frame (no zoom, no portrait mode).</li>
<li>Each photo is loaded upright (EXIF rotation applied). <code>cv2.findChessboardCornersSB</code> finds the inner corners
on a downscaled copy; they are refined with <code>cv2.cornerSubPix</code> on the full-resolution image.</li>
<li><code>cv2.calibrateCamera</code> (Zhang's method) estimates the intrinsic matrix $K$ and the distortion coefficients
$[k_1, k_2, p_1, p_2, k_3]$ by minimising the reprojection error over all corners of all views.</li>
</ol>
<p>{n_used} photos at the full {cw}×{ch} resolution were used. {n_rej} other photos were excluded automatically because
they had been saved at a reduced size (902×1600) or in landscape orientation: one calibration must use a single pixel grid.
With only {n_used} views, the high-order radial term was fixed ($k_3 = 0$, option <i>Fix k3</i>) to avoid over-fitting.</p>

<h3>1.2 Results</h3>
$$K = \\begin{{pmatrix}} f_x & 0 & c_x \\\\ 0 & f_y & c_y \\\\ 0 & 0 & 1 \\end{{pmatrix}}
 = \\begin{{pmatrix}} {K[0][0]:.2f} & 0 & {K[0][2]:.2f} \\\\ 0 & {K[1][1]:.2f} & {K[1][2]:.2f} \\\\ 0 & 0 & 1 \\end{{pmatrix}}\\ \\text{{px}}$$
<table><thead><tr><th>Parameter</th><th class=n>Value</th><th class=n>Std. deviation</th><th>Meaning</th></tr></thead><tbody>
<tr><td>$f_x$, $f_y$</td><td class=n>{K[0][0]:.2f}, {K[1][1]:.2f} px</td><td class=n>{sd.get('fx', 0):.1f}, {sd.get('fy', 0):.1f} px</td><td>focal length in pixel units</td></tr>
<tr><td>$c_x$, $c_y$</td><td class=n>{K[0][2]:.2f}, {K[1][2]:.2f} px</td><td class=n>{sd.get('cx', 0):.1f}, {sd.get('cy', 0):.1f} px</td><td>principal point (image centre is {cw / 2:.0f}, {ch / 2:.0f})</td></tr>
<tr><td>$k_1$, $k_2$, $k_3$</td><td class=n>{dist[0]:+.4f}, {dist[1]:+.4f}, {dist[4]:+.4f}</td><td class=n>{sd.get('k1', 0):.4f}, {sd.get('k2', 0):.4f}, fixed</td><td>radial distortion</td></tr>
<tr><td>$p_1$, $p_2$</td><td class=n>{dist[2]:+.5f}, {dist[3]:+.5f}</td><td class=n>{sd.get('p1', 0):.4f}, {sd.get('p2', 0):.4f}</td><td>tangential distortion</td></tr>
<tr><td>Field of view</td><td class=n>{calib['fov_x_deg']:.1f}° × {calib['fov_y_deg']:.1f}°</td><td></td><td>horizontal × vertical</td></tr>
<tr><td>RMS reprojection error</td><td class=n>{calib['rms_reprojection_error_px']:.3f} px</td><td></td><td>over {n_used} views × {pat[0] * pat[1]} corners</td></tr>
</tbody></table>

<figure><img src="{figs['calib']['corners']}" style="max-height:270px"><figcaption><b>Figure 1.</b> Detected inner corners on
calibration photo <code>{esc(figs['calib'].get('corners_name', ''))}</code> ({pat[0]}×{pat[1]} corners, drawn row by row).</figcaption></figure>
<figure><img src="{figs['calib']['undistort']}" style="max-height:270px"><figcaption><b>Figure 2.</b> The same photo before and after
removing lens distortion with the estimated coefficients.</figcaption></figure>
<figure><img src="{figs['calib']['errors']}" style="width:78%"><figcaption><b>Figure 3.</b> RMS reprojection error of each calibration view.</figcaption></figure>

<div class="note"><b>Assessment.</b> The RMS error of {calib['rms_reprojection_error_px']:.2f} px is higher than the ≈1 px usually reached with a
phone. The main reasons are the small number of usable views ({n_used}), a board printed on paper that was not perfectly flat,
and some photos taken at steep angles. The uncertainty of $f_x$ is about ±{sd.get('fx', 0):.0f} px
(±{sd.get('fx', 0) / K[0][0] * 100:.1f} %), which by itself changes measured lengths by the same percentage.</div>

<!-- ======================================================================= -->
<h2>2 &nbsp;Step 2: Measuring real-world 2D dimensions</h2>
<h3>2.1 Perspective projection and its inverse</h3>
<p>A point $(X, Y, Z)$ in camera coordinates (metres, $Z$ along the optical axis) projects to the ideal (undistorted) pixel</p>
$$u = f_x \\frac{{X}}{{Z}} + c_x, \\qquad v = f_y \\frac{{Y}}{{Z}} + c_y .$$
<p>One image cannot give $Z$, so the distance from the camera to the object is measured with a tape measure. For an object
whose measured face is flat and parallel to the image plane, every point of that face has the same depth $Z$, and the
projection can be inverted:</p>
$$X = Z\\,\\frac{{u - c_x}}{{f_x}}, \\qquad Y = Z\\,\\frac{{v - c_y}}{{f_y}} .$$
<p>The script (<code>scripts/step2_measure.py</code>, also the <i>Measure</i> tab of the web app):</p>
<ol>
<li>loads the photo upright; if its resolution differs from the calibration but the aspect ratio is the same, $K$ is
scaled accordingly (a rotated photo is refused);</li>
<li>takes the four clicked corners TL, TR, BR, BL;</li>
<li>removes lens distortion and normalises them with <code>cv2.undistortPoints</code>, giving
$x = (u - c_x)/f_x$ and $y = (v - c_y)/f_y$ of the ideal pinhole camera;</li>
<li>back-projects them to $P = (xZ, yZ, Z)$;</li>
<li>reports width = mean(|TL TR|, |BL BR|) and height = mean(|TL BL|, |TR BR|). The difference between opposite
edges is shown as a tilt warning, and a Monte-Carlo run (±1 cm distance, ±2 px clicks) gives the ± uncertainty.</li>
</ol>

<h3>2.2 Worked example: {esc(ex_group['object'])}</h3>
<figure><img src="{figs['example']}" style="max-height:250px"><figcaption><b>Figure 4.</b> Left: the full {ex_group['size']} photo taken from
{ex['Z']:.4f} m, with the object boxed in red. Right: a magnified view of the four clicked corners.
At this distance the object covers only about {ex['res']['pixel_width']:.0f}×{ex['res']['pixel_height']:.0f} pixels.</figcaption></figure>
<table><thead><tr><th>Corner</th><th class=n>u (px)</th><th class=n>v (px)</th><th class=n>(u−c<sub>x</sub>)/f<sub>x</sub></th>
<th class=n>(v−c<sub>y</sub>)/f<sub>y</sub></th><th class=n>x undist.</th><th class=n>y undist.</th><th class=n>X (cm)</th><th class=n>Y (cm)</th></tr></thead>
<tbody>{ex_rows}</tbody></table>
<p>With $Z = {ex['Z']:.4f}$ m, $f_x = {cam.K[0, 0]:.2f}$, $f_y = {cam.K[1, 1]:.2f}$, $c_x = {cam.K[0, 2]:.2f}$, $c_y = {cam.K[1, 2]:.2f}$:
edges top {ex['top'] * 100:.2f} cm, bottom {ex['bottom'] * 100:.2f} cm, left {ex['left'] * 100:.2f} cm, right {ex['right'] * 100:.2f} cm, so</p>
$$W = \\tfrac12({ex['top'] * 100:.2f} + {ex['bottom'] * 100:.2f}) = {ex['width'] * 100:.2f}\\ \\text{{cm}}, \\qquad
  H = \\tfrac12({ex['left'] * 100:.2f} + {ex['right'] * 100:.2f}) = {ex['height'] * 100:.2f}\\ \\text{{cm}}$$
<p>compared with ruler values of {ex_group['true_w']:.2f} cm × {ex_group['true_h']:.2f} cm. The plain pinhole formula
$W \\approx Z\\,\\ell_{{px}}/f$ gives {res['simple_pinhole_cm']['width']:.2f} × {res['simple_pinhole_cm']['height']:.2f} cm, so lens
distortion matters little here because the object is near the image centre. The estimated uncertainty is
±{res['width_sigma_cm']:.2f} cm (width) and ±{res['height_sigma_cm']:.2f} cm (height).</p>

<!-- ======================================================================= -->
<h2>3 &nbsp;Step 3: Validation experiment</h2>
<h3>3.1 Setup</h3>
<ul>
<li><b>Objects:</b> {len(groups)} rectangular objects; the width and the height of each were measured, giving
<b>{S['n']} measurements</b>.</li>
<li><b>Distance:</b> {dist_txt} between the camera lens and the object's front face, measured with a tape measure
(more than the required 2 m). The phone was pointed straight at each object so that its face was roughly parallel to the sensor.</li>
<li><b>Ground truth:</b> each dimension measured with a ruler.</li>
<li><b>Measurement:</b> the four corners were clicked in the web app (same code as <code>step2_measure.py</code>) and each result
was logged with its ground truth; the log (<code>data/validation.csv</code>) also stores the clicked pixels, so every value can be
recomputed. Statistics and plots come from <code>scripts/step3_validate.py</code>.</li>
</ul>
<div class="grid5">{tiles}</div>
<p class="meta" style="font-size:8.6pt;margin-top:-2pt"><b>Figure 5.</b> Every measured object with the four clicked corners (crops of the original photos).
Values are measured / true.</p>

<h3>3.2 All measurements</h3>
{table}
<div class="note"><b>Calibration used for the logged values.</b> {a.session_note}
Recomputing all {S['n']} values from the stored clicks with the calibration of Section 1 changes them by at most
{rc['max_diff_cm']:.2f} cm ({rc['max_diff_pct']:.1f} %), and the MAPE becomes {rc['mape_pct']:.2f} % instead of
{S['mape_pct']:.2f} %, so the conclusions below do not depend on which of the two calibration runs is used.</div>

<h3>3.3 Error statistics</h3>
<div class="kpis">
  <div class="kpi"><b>{S['mape_pct']:.2f} %</b><span>Mean abs. % error</span></div>
  <div class="kpi"><b>{S['mae_cm']:.2f} cm</b><span>Mean abs. error</span></div>
  <div class="kpi"><b>{S['rmse_cm']:.2f} cm</b><span>RMSE</span></div>
  <div class="kpi"><b>{S['mean_rel_error_pct']:+.2f} %</b><span>Mean signed error (bias)</span></div>
</div>
{stat_table}
<div class="two">
<figure><img src="assets/measured_vs_true.png"><figcaption><b>Figure 6.</b> Measured vs. true dimension with the ideal line $y = x$.</figcaption></figure>
<figure><img src="assets/error_hist.png"><figcaption><b>Figure 7.</b> Distribution of the relative errors.</figcaption></figure>
</div>
<figure><img src="assets/errors.png" style="width:78%"><figcaption><b>Figure 8.</b> Signed error of each measurement in cm and in %.</figcaption></figure>

<h3>3.4 Discussion</h3>
<p><b>The error is mostly systematic.</b> {sum(1 for v in rel if v < 0)} of the {S['n']} measurements are too small, the mean
relative error is {S['mean_rel_error_pct']:+.2f} % (95 % CI of the mean error in cm entirely below zero) and the fit slope is
$a = {S['fit_slope']:.3f}$ with $R^2 = {S['fit_r2']:.3f}$: the measurements are proportional to the truth but about
{(1 - S['fit_slope']) * 100:.0f} % too small. A proportional error comes from the scale factor $Z/f$ of the back-projection,
not from clicking (click errors would be random and would not depend on size). Possible causes, roughly in order of likelihood:</p>
<ol>
<li><b>Focus distance (focus breathing).</b> The calibration photos were taken with the board at arm's length, the validation
photos at {dist_m:.1f} m. When a phone lens focuses closer, the image distance and therefore the effective focal length in
pixels increase. Using the close-focus $f$ for distant objects makes $X = Z(u - c_x)/f$ too small, which matches the sign
of the observed error.</li>
<li><b>Calibration quality.</b> Only {n_used} views with an RMS error of {calib['rms_reprojection_error_px']:.2f} px were usable;
$f$ is less certain than with 15–25 good views.</li>
<li><b>Distance reference.</b> A 5 % error at {dist_m:.2f} m corresponds to about {0.05 * dist_m * 100:.0f} cm. The depth in the model is
measured from the camera's optical centre (inside the phone) to the object's front face; small offsets in where the tape starts
and ends add a scale error.</li>
</ol>
<p><b>Random part.</b> After the bias, the spread is ±{S['std_rel_error_pct']:.1f} % (std of the relative error). It comes
from the small image size of the objects (around 100–200 px at this distance, so a 2 px click error is already 1–2 %), from
rounded or soft box edges, and from objects not exactly parallel to the sensor. The two clear outliers fit this:
the Raspberry Pi charger (width {rows[10]['rel_error_pct']:+.1f} %, height {rows[11]['rel_error_pct']:+.1f} %) is not a sharp rectangle,
and the ProBox height ({rows[17]['rel_error_pct']:+.1f} %) is the only large over-estimate, which suggests a tilted box or a
corner clicked outside the edge.</p>
<p><b>Improvements.</b> Calibrate with 15–25 sharp views and the same focus as the measurement photos (focus locked at about
2 m, or a board large enough to be photographed from several metres); use a tripod and a laser distance meter; photograph
larger objects or move the camera closer than ≈2 m when allowed. No correction factor was applied: fitting one to these 20
values and then reporting the same 20 values would hide the real error.</p>

<!-- ======================================================================= -->
<div class="pagebreak"></div>
<div id="theory"></div>
<h3>Numerical verification of the derivation</h3>
<p><code>python -m cvcore.stereo_theory</code> (and <i>Run the check</i> on the Theory tab) builds a random oblique two-camera
rig (yaw 30°, pitch 5°, roll 3°, baseline ≈0.83 m), projects 50 random points into both cameras and checks every
equation above. All errors are at floating-point round-off level:</p>
<table><thead><tr><th>Check</th><th class=n>Max. error</th></tr></thead><tbody>{checks_rows}</tbody></table>

<!-- ======================================================================= -->
<h2>5 &nbsp;Repository and web application</h2>
<p>All code is in <a href="{esc(a.repo)}">{esc(a.repo)}</a>, with a README for the repository and a usage block at the top
of every script (<code>python scripts/&lt;name&gt;.py -h</code>). The web application at <a href="{esc(a.live)}">{esc(a.live)}</a>
has a home page that lists the course assignments; the Module 2 page has the tabs Calibrate, Measure, Validate and Theory,
which run the same <code>cvcore</code> functions as the scripts. <code>tests/test_synthetic.py</code> checks the whole
pipeline end to end on a synthetic camera with known parameters.</p>

<script>
(async () => {{
  const md = {json.dumps(theory_md).replace("</", "<\\/")};
  const math = []; const keep = (s) => `@@MATH${{math.push(s) - 1}}@@`;
  const prot = md.replace(/\\$\\$[\\s\\S]+?\\$\\$/g, keep).replace(/\\$[^$\\n]+?\\$/g, keep);
  const escH = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  document.getElementById('theory').innerHTML =
    marked.parse(prot).replace(/@@MATH(\\d+)@@/g, (_, i) => escH(math[+i]))
      .replace(/<h1>/, '<h1>4 &nbsp;');
  await MathJax.startup.promise;
  await MathJax.typesetPromise();
  document.body.setAttribute('data-ready', '1');
}})();
</script>
</body></html>"""


# --------------------------------------------------------------------------- #
def find_browser() -> str | None:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b if Path(b).exists() else shutil.which(b)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", default=str(ROOT / "data" / "chessimages"),
                    help="folder with the original calibration + measurement photos")
    ap.add_argument("--calib", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--csv", default=str(ROOT / "data" / "validation.csv"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--panther-id", required=True)
    ap.add_argument("--phone", required=True)
    ap.add_argument("--repo", default="https://github.com/MYShaikh/Module2")
    ap.add_argument("--live", default="https://csc8830-homework2.onrender.com")
    ap.add_argument("--video", default="", help="optional link to the demo video")
    ap.add_argument("--example", default="Mouse Box", help="object used for the Step 2 worked example")
    ap.add_argument("--session-note", default="",
                    help="HTML sentence describing the calibration the web app held during the measuring session")
    ap.add_argument("--out", default=str(ROOT / "docs" / "Module2_Report.pdf"))
    a = ap.parse_args()

    photos = Path(a.photos)
    ASSETS.mkdir(parents=True, exist_ok=True)
    calib = json.loads(Path(a.calib).read_text())

    # Step 3 statistics and plots (same code as scripts/step3_validate.py)
    rep_dir = ROOT / "data" / "validation_report"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "step3_validate.py"), "--csv", a.csv,
                    "--out-dir", str(rep_dir)], check=True, stdout=subprocess.DEVNULL)
    stats = json.loads((rep_dir / "stats.json").read_text())
    for f in ("measured_vs_true.png", "errors.png", "error_hist.png"):
        shutil.copyfile(rep_dir / f, ASSETS / f)

    records = validation.records_from_csv(Path(a.csv).read_text())
    rows = stats["rows"]

    # group the width/height rows of each photo into one object
    groups: dict[str, dict] = {}
    for rec in records:
        g = groups.setdefault(rec["image"], {"image": rec["image"], "object": rec["object"],
                                             "points": parse_points(rec["points"]),
                                             "distance_m": float(rec["distance_m"])})
        dim = rec["dimension"].lower()[0]
        g[f"meas_{dim}"] = float(rec["measured_cm"]); g[f"true_{dim}"] = float(rec["true_cm"])
    groups_l = list(groups.values())

    figs = {"calib": calibration_figures(calib, photos)}
    measurement_figures(groups_l, photos)
    ex_group = next((g for g in groups_l if g["object"].lower() == a.example.lower()), groups_l[0])
    h, w = load_image(photos / ex_group["image"]).shape[:2]
    figs["example"] = full_frame_figure(ex_group, photos)
    ex = worked_example(calib, ex_group, w, h)
    rc = recompute_check(calib, records, photos)

    theory_md = (ROOT / "docs" / "theory.md").read_text(encoding="utf-8")
    checks = stereo_theory.verify()["checks"]

    page = OUT_DIR / "report.html"
    page.write_text(build_html(a, calib, stats, rows, groups_l, figs, ex, ex_group, theory_md, checks, rc), encoding="utf-8")
    print(f"HTML written to {page}")

    browser = find_browser()
    if not browser:
        print("No Chrome/Edge found: open docs/report/report.html in a browser and print it to PDF.")
        return
    out = Path(a.out).resolve()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", "--virtual-time-budget=30000",
                    f"--print-to-pdf={out}", page.resolve().as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"PDF written to {out}")


if __name__ == "__main__":
    main()
