"""
Module 2 blueprint: REST API + page for calibration, measurement, validation, theory.

All computer-vision work is delegated to cvcore/ (the same code the CLI scripts
use), so the web demo and the scripts give identical numbers.
"""

from __future__ import annotations

import base64
import json
import shutil
import threading
import uuid
from pathlib import Path

import cv2
from flask import Blueprint, Response, abort, jsonify, render_template, request, send_file

from cvcore import calibration, measurement, stereo_theory, validation
from cvcore.imageio import load_image, to_jpeg_bytes

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data" / "webapp_state"
UPLOADS = STATE / "uploads"
CALIB_FILE = STATE / "calibration.json"
VALID_FILE = STATE / "validation.json"
SAMPLES = ROOT / "data" / "samples"
UPLOADS.mkdir(parents=True, exist_ok=True)

# The committed calibration of the phone used for the submission. Free hosts
# (Render) wipe data/webapp_state/ on every restart, so seed the live state
# from this file whenever no calibration is present.
DEFAULT_CALIB = ROOT / "data" / "calibration.json"
if not CALIB_FILE.exists() and DEFAULT_CALIB.exists():
    shutil.copyfile(DEFAULT_CALIB, CALIB_FILE)

bp = Blueprint("module2", __name__, template_folder="templates")
_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _b64jpg(img, max_dim=900, q=80) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(to_jpeg_bytes(img, max_dim, q)).decode()


def _err(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


def _get_calib() -> dict | None:
    return json.loads(CALIB_FILE.read_text()) if CALIB_FILE.exists() else None


def _calib_summary(c: dict | None) -> dict | None:
    if not c:
        return None
    keys = ["fx", "fy", "cx", "cy", "image_width", "image_height", "rms_reprojection_error_px",
            "fov_x_deg", "fov_y_deg", "dist_coeffs", "camera_matrix", "created", "square_size_mm",
            "pattern_size_inner_corners", "per_view_errors_px", "used_images", "rejected_images",
            "std_deviation", "source"]
    return {k: c.get(k) for k in keys}


def _load_records() -> list[dict]:
    return json.loads(VALID_FILE.read_text()) if VALID_FILE.exists() else []


def _save_records(recs: list[dict]) -> None:
    for i, r in enumerate(recs, 1):
        r["id"] = i
        r.setdefault("rid", uuid.uuid4().hex[:10])
    VALID_FILE.write_text(json.dumps(recs, indent=1))


# Same idea for the Step 3 log: start from the committed 20 measurements
# (data/validation.csv) when the live state has no log yet.
DEFAULT_VALID = ROOT / "data" / "validation.csv"
if not VALID_FILE.exists() and DEFAULT_VALID.exists():
    _save_records([{k: r.get(k) for k in validation.FIELDS if k != "id"}
                   for r in validation.records_from_csv(DEFAULT_VALID.read_text(encoding="utf-8-sig"))])


def _validation_payload():
    recs = _load_records()
    return {"records": recs, "stats": validation.compute_stats(recs)}


# --------------------------------------------------------------------------- #
# page
# --------------------------------------------------------------------------- #
@bp.route("/")
def page():
    return render_template("module2.html")


@bp.route("/checkerboard.pdf")
def checkerboard():
    paper = request.args.get("paper", "a4")
    f = ROOT / "data" / f"checkerboard_10x7_25mm_{'letter' if paper == 'letter' else 'a4'}.pdf"
    if not f.exists():
        abort(404)
    return send_file(f, as_attachment=True)


# --------------------------------------------------------------------------- #
# Step 1 - calibration
# --------------------------------------------------------------------------- #
@bp.get("/api/calibration")
def get_calibration():
    return jsonify({"calibration": _calib_summary(_get_calib())})


@bp.post("/api/calibrate")
def run_calibration():
    files = request.files.getlist("images")
    if len(files) < 5:
        return _err("Upload at least 5 checkerboard photos (15-25 recommended).")
    try:
        cols, rows = int(request.form.get("cols", 9)), int(request.form.get("rows", 6))
        square = float(request.form.get("square_mm", 25))
    except ValueError:
        return _err("Inner corners and square size must be numbers.")
    fix_k3 = request.form.get("fix_k3") in ("1", "true", "on")

    thumbs: dict[str, tuple] = {}

    def gen():
        for f in files:
            try:
                img = load_image(f.read())
            except Exception:  # unreadable file -> skip, reported as rejected
                continue
            s = min(1.0, 600 / max(img.shape[:2]))
            thumbs[f.filename] = (cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s)
            if "__first__" not in thumbs:
                thumbs["__first__"] = (img, 1.0)
            yield f.filename, img

    try:
        res, corners = calibration.calibrate(gen(), (cols, rows), square, fix_k3=fix_k3)
    except ValueError as e:
        return _err(str(e))

    d = res.to_dict()
    d["source"] = "web upload"
    with _lock:
        CALIB_FILE.write_text(json.dumps(d, indent=2))

    detections = []
    for name, err in zip(res.used_images, res.per_view_errors):
        small, s = thumbs[name]
        detections.append({"name": name, "error_px": err,
                           "image": _b64jpg(calibration.draw_corners(small, (cols, rows), corners[name] * s), 600, 75)})
    first = thumbs["__first__"][0]
    preview = _b64jpg(calibration.undistort_preview(first, res.camera_matrix, res.dist_coeffs), 1400, 80)
    return jsonify({"calibration": _calib_summary(d), "detections": detections, "undistort_preview": preview})


@bp.post("/api/calibration")
def upload_calibration():
    """Load a calibration JSON produced earlier (CLI or a previous web session)."""
    f = request.files.get("file")
    try:
        d = json.loads(f.read()) if f else request.get_json(force=True)
        measurement.CameraModel.from_dict(d)  # validates the required fields
    except Exception as e:
        return _err(f"Not a valid calibration file: {e}")
    d.setdefault("fx", d["camera_matrix"][0][0]); d.setdefault("fy", d["camera_matrix"][1][1])
    d.setdefault("cx", d["camera_matrix"][0][2]); d.setdefault("cy", d["camera_matrix"][1][2])
    d["source"] = "uploaded JSON"
    with _lock:
        CALIB_FILE.write_text(json.dumps(d, indent=2))
    return jsonify({"calibration": _calib_summary(d)})


@bp.get("/api/calibration/download")
def download_calibration():
    if not CALIB_FILE.exists():
        abort(404)
    return send_file(CALIB_FILE, as_attachment=True, download_name="calibration.json")


@bp.delete("/api/calibration")
def delete_calibration():
    CALIB_FILE.unlink(missing_ok=True)
    return jsonify({"calibration": None})


# --------------------------------------------------------------------------- #
# Step 2 - measurement
# --------------------------------------------------------------------------- #
@bp.post("/api/image")
def upload_image():
    f = request.files.get("image")
    if not f:
        return _err("No image uploaded.")
    try:
        img = load_image(f.read())
    except Exception:
        return _err("Could not read that file as an image (JPEG, PNG or HEIC).")
    h, w = img.shape[:2]
    iid = uuid.uuid4().hex[:12]
    # re-encode upright (EXIF applied) so browser and server see the same pixel grid
    (UPLOADS / f"{iid}.jpg").write_bytes(to_jpeg_bytes(img, None, 93))
    (UPLOADS / f"{iid}.json").write_text(json.dumps({"name": f.filename, "width": w, "height": h}))
    out = {"id": iid, "name": f.filename, "width": w, "height": h, "url": f"uploads/{iid}.jpg"}
    c = _get_calib()
    if c:
        try:
            _, note = measurement.CameraModel.from_dict(c).for_image(w, h)
            out["calibration_note"] = note
        except ValueError as e:
            out["calibration_error"] = str(e)
    return jsonify(out)


@bp.get("/uploads/<iid>.jpg")
def get_upload(iid):
    p = UPLOADS / f"{Path(iid).name}.jpg"
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/jpeg", max_age=3600)


@bp.post("/api/measure")
def measure():
    c = _get_calib()
    if not c:
        return _err("No calibration loaded. Run Step 1 first (or upload a calibration.json).")
    j = request.get_json(force=True)
    meta = UPLOADS / f"{Path(str(j.get('image_id', ''))).name}.json"
    if not meta.exists():
        return _err("Image not found on the server; upload it again.")
    info = json.loads(meta.read_text())
    try:
        cam, note = measurement.CameraModel.from_dict(c).for_image(info["width"], info["height"])
        r = measurement.measure(
            j["points"], cam, float(j["distance_m"]), j.get("mode", "rect"), j.get("distance_type", "depth"),
            float(j.get("sigma_distance_m", 0.01)), float(j.get("sigma_px", 2.0)),
        )
    except (ValueError, KeyError, TypeError) as e:
        return _err(str(e))
    r["calibration_note"] = note
    r["image"] = info["name"]
    return jsonify(r)


# --------------------------------------------------------------------------- #
# Step 3 - validation log
# --------------------------------------------------------------------------- #
@bp.get("/api/validation")
def get_validation():
    return jsonify(_validation_payload())


@bp.post("/api/validation")
def add_validation():
    j = request.get_json(force=True)
    new = j.get("records") or [j]
    clean = []
    for r in new:
        try:
            float(r["true_cm"]); float(r["measured_cm"])
        except (KeyError, TypeError, ValueError):
            return _err("Each record needs numeric true_cm and measured_cm.")
        if float(r["true_cm"]) <= 0:
            return _err("Ground truth must be positive.")
        clean.append({k: r.get(k) for k in validation.FIELDS if k != "id"})
    with _lock:
        recs = _load_records() + clean
        _save_records(recs)
    return jsonify(_validation_payload())


@bp.delete("/api/validation/<rid>")
def delete_validation(rid):
    with _lock:
        _save_records([r for r in _load_records() if r.get("rid") != rid])
    return jsonify(_validation_payload())


@bp.delete("/api/validation")
def clear_validation():
    with _lock:
        _save_records([])
    return jsonify(_validation_payload())


@bp.get("/api/validation/export.csv")
def export_validation():
    csv_text = validation.records_to_csv(_load_records())
    return Response(csv_text, mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=validation_measurements.csv"})


@bp.post("/api/validation/import")
def import_validation():
    f = request.files.get("file")
    if not f:
        return _err("No CSV uploaded.")
    try:
        recs = validation.records_from_csv(f.read().decode("utf-8-sig"))
    except Exception as e:
        return _err(f"Could not parse CSV: {e}")
    recs = [{k: r.get(k) for k in validation.FIELDS if k != "id"} for r in recs
            if r.get("true_cm") and r.get("measured_cm")]
    with _lock:
        base = [] if request.form.get("replace") in ("1", "true", "on") else _load_records()
        _save_records(base + recs)
    return jsonify(_validation_payload())


@bp.post("/api/validation/sample")
def load_sample():
    p = SAMPLES / "synthetic_validation.csv"
    if not p.exists():
        return _err("Sample not generated. Run: python tests/test_synthetic.py --save-sample")
    recs = validation.records_from_csv(p.read_text())
    with _lock:
        _save_records([{k: r.get(k) for k in validation.FIELDS if k != "id"} for r in recs])
    return jsonify(_validation_payload())


# --------------------------------------------------------------------------- #
# Theory
# --------------------------------------------------------------------------- #
@bp.get("/api/theory")
def theory_md():
    return Response((ROOT / "docs" / "theory.md").read_text(), mimetype="text/markdown")


@bp.post("/api/theory/verify")
def theory_verify():
    j = request.get_json(silent=True) or {}
    try:
        res = stereo_theory.verify(
            seed=int(j.get("seed", 7)),
            yaw=float(j.get("yaw", 30)), pitch=float(j.get("pitch", 5)), roll=float(j.get("roll", 3)),
            baseline=tuple(float(v) for v in j.get("baseline", (-0.8, 0.05, 0.2))),
        )
    except Exception as e:  # e.g. geometry with no common field of view
        return _err(f"Could not build that rig: {e}")
    return jsonify(res)
