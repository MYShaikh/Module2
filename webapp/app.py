"""
README - webapp/app.py   (web demonstration for all CSc 8830 assignments)
=========================================================================
Flask web application. The home page ("/") lists every assignment module;
each module is a Flask Blueprint mounted under /moduleN. Module 2 provides:

    /module2#calibrate   Step 1  upload checkerboard photos -> OpenCV calibration
    /module2#measure     Step 2  upload a photo, click the object's corners,
                                 enter the distance -> real width / height
    /module2#validate    Step 3  validation log (>= 20 measurements), error
                                 statistics and charts, CSV import / export
    /module2#theory      Theory  two-camera derivation + live numerical check

Run locally (from the repo root):
    pip install -r requirements.txt
    python -m webapp.app                 # http://127.0.0.1:5000
    python -m webapp.app --host 0.0.0.0  # reachable from your phone on the same Wi-Fi

Production (Render / Railway / any Docker host):
    gunicorn -w 1 --threads 4 -t 300 -b 0.0.0.0:$PORT webapp.app:app

State (current calibration, validation log, uploaded photos) is kept on disk
in data/webapp_state/. It is single-user by design: this is a course demo.

Adding a future module: create webapp/moduleN.py with a Blueprint, register it
below and append an entry to MODULES.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flask import Flask, render_template

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.module2 import bp as module2_bp  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 400 * 1024 * 1024  # 25 phone photos at full resolution
app.register_blueprint(module2_bp, url_prefix="/module2")

# Registry shown on the home page. Add a dict per assignment module.
MODULES = [
    {
        "number": 2,
        "title": "Camera calibration and single-view metrology",
        "summary": "Calibrate a smartphone camera, measure real object dimensions from one photo "
                   "using perspective projection, validate on 20 measurements, and derive the "
                   "two-camera projection relation.",
        "url": "/module2/",
        "steps": ["Calibrate", "Measure", "Validate", "Theory"],
    },
]


@app.route("/")
def home():
    return render_template("home.html", modules=MODULES)


@app.errorhandler(413)
def too_large(_):
    return {"error": "Upload too large (limit 400 MB). Send fewer or smaller photos."}, 413


def main():
    ap = argparse.ArgumentParser(description="CSc 8830 web demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    app.run(host=a.host, port=a.port, debug=a.debug)


if __name__ == "__main__":
    main()
