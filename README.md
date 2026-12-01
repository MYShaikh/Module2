# CSc 8830 Computer Vision: Module 2 Assignment

Smartphone camera calibration, single-view measurement of real object dimensions with the perspective projection equations, a 20-measurement validation experiment, and the two-camera projection derivation, all runnable from the command line **and** from a web application.

> **Author:** Mohammad Yusuf I Shaikh  **Panther ID:** 002823136  **Repo:** https://github.com/MYShaikh/Module2  **Live demo:** https://csc8830-homework2.onrender.com (free tier: the first visit after idle takes ~30–60 s to wake)

| Assignment part | Script (CLI) | Web app | Core code |
|---|---|---|---|
| Step 1: camera calibration (OpenCV, smartphone) | `scripts/step1_calibrate.py` | `/module2/#calibrate` | `cvcore/calibration.py` |
| Step 2: real-world 2D dimensions via perspective projection | `scripts/step2_measure.py` | `/module2/#measure` | `cvcore/measurement.py` |
| Step 3: validation, 20 measurements at > 2 m, error statistics | `scripts/step3_validate.py` | `/module2/#validate` | `cvcore/validation.py` |
| Theory: two-camera relation | `python -m cvcore.stereo_theory` | `/module2/#theory` | `docs/theory.md`, `docs/theory.pdf`, `cvcore/stereo_theory.py` |
| Self-test on synthetic data | `tests/test_synthetic.py` |  |  |

Every script has its own README block at the top (`python scripts/<name>.py -h` prints it).

---

## 1. Install

```bash
git clone https://github.com/<you>/<repo>.git
cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_synthetic.py --save-sample             # should print RESULT: PASS
```

Python 3.9+ is required. `requirements.txt` installs the desktop OpenCV build (needed for the click window in Step 2). For a server, use `requirements-server.txt` (headless OpenCV + gunicorn).

## 2. Repository layout

```
cvcore/                 shared library (all the math lives here)
  imageio.py            loads photos upright (applies the phone's EXIF rotation; HEIC supported)
  calibration.py        Step 1: checkerboard detection, cv2.calibrateCamera, previews
  measurement.py        Step 2: undistortion, back-projection X = Z(u-cx)/fx, uncertainty
  validation.py         Step 3: error statistics, CSV in/out
  stereo_theory.py      Theory: numerical verification of every derived equation
scripts/
  make_checkerboard.py  printable 10x7 board (A4 / Letter)
  step1_calibrate.py    Step 1 CLI
  step2_measure.py      Step 2 CLI (click window with magnifier, or --points)
  step3_validate.py     Step 3 CLI (summary.txt, stats.json, 3 plots)
  make_report.py        builds the submission PDF (docs/Module2_Report.pdf) from the data below
webapp/
  app.py                Flask app: home page lists every module (add future modules here)
  module2.py            Module 2 REST API + page
  templates/, static/   UI (JS libraries and fonts vendored, so it works offline)
docs/
  theory.md / theory.pdf   typed derivation for the report
tests/test_synthetic.py    end-to-end test with a known camera
data/                   checkerboard PDFs, synthetic sample data, your outputs
  chessimages/          the original Pixel 10 photos: 1-26.jpeg calibration, the rest measurement
  calibration.json      Step 1 result used for the submission
  validation.csv        Step 3 log: 20 measurements at 2.1336 m (7 ft)
```

## 3. Doing the experiment

### Step 1: calibrate the phone camera

1. Print `data/checkerboard_10x7_25mm_letter.pdf` (or `_a4.pdf`) at **100 % scale**. It has 10 × 7 squares, so **9 × 6 inner corners**. Tape it flat to cardboard or a clipboard.
2. Measure the printed square with a ruler (measure 8 squares and divide by 8). Use that value, not 25 mm, if they differ.
3. With the **main 1× camera**, take 15–25 sharp photos: board tilted up to about 45° in different directions, at different distances, and placed in different parts of the frame including near the corners. Keep the **same resolution and orientation** (landscape or portrait) you will use for measuring. No zoom, no portrait mode.
4. Run either:

```bash
python scripts/step1_calibrate.py --images data/calib_images --cols 9 --rows 6 --square-mm 25
```

or open the web app, go to **1 Calibrate**, drop the photos and press **Run calibration**.

The result (`data/calibration.json`) holds the camera matrix

$$K = \begin{pmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{pmatrix}$$

and the distortion coefficients `[k1, k2, p1, p2, k3]`. An RMS reprojection error below about 1 px is good for a phone. If one photo's error is far above the others, delete it and re-run.

### Step 2: measure an object

The measured face of the object should be flat and **parallel to the phone** (hold the phone square to it; a tripod or a book stack helps). Measure the distance from the phone's camera lens to the object's face with a tape measure or laser meter. It must be **greater than 2 m**.

```bash
# interactive: click TL, TR, BR, BL in the window; a magnifier window helps you hit the corners
python scripts/step2_measure.py --image data/measure/book.jpg --distance 2.50

# log the result for Step 3 together with the ruler ground truth (width,height in cm)
python scripts/step2_measure.py --image data/measure/book.jpg --distance 2.50 \
       --object "Textbook" --true-cm 21.0,27.6 --log data/validation.csv
```

In the web app (**2 Measure**): choose the photo, click the four corners (drag to adjust, arrow keys nudge by 0.5 px), enter the distance, press **Measure**, then fill in the ruler values and **Add to log**.

How it works: each clicked pixel is undistorted with the calibration and back-projected onto the plane at depth $Z$:

$$X = Z\,\frac{u - c_x}{f_x}, \qquad Y = Z\,\frac{v - c_y}{f_y}$$

Width and height are the distances between the back-projected corners (each averaged over the two opposite edges). The app also reports the plain pinhole estimate $Z\,\ell/f$, the edge mismatch (a tilt warning), and a ± uncertainty from Monte-Carlo propagation of the distance and click errors. If you measured the distance from the lens straight to the object's centre instead of perpendicular to its face, choose "range" (`--distance-type range`) and the depth is corrected as $Z = D/\sqrt{1 + x_c^2 + y_c^2}$.

### Step 3: validate with 20 measurements

Plan 20 measured dimensions, for example the width **and** height of 10 flat objects (book cover, A4 sheet, laptop lid, poster, picture frame, door sign, monitor, cereal box, tablet, whiteboard), all photographed from **more than 2 m**. Measure each dimension with a ruler for ground truth.

```bash
python scripts/step3_validate.py --csv data/validation.csv
```

or open **3 Validate** in the web app (Export CSV gives the same file). Reported statistics: mean error (bias) with its 95 % confidence interval, standard deviation, MAE, RMSE, median and maximum absolute error, MAPE, mean and standard deviation of relative error, counts within 1 / 2 / 5 %, and a linear fit `measured = a·true + b` with R². Plots are written to `data/validation_report/`.

Interpreting results: slope `a ≠ 1` means a scale error (focal length or distance off); intercept `b ≠ 0` means a constant offset (for example, clicking just outside the edges); large scatter usually comes from imprecise clicks on small objects or a tilted object.

> "Load synthetic demo data" in the web app and `data/samples/synthetic_validation.csv` contain **simulated** measurements generated by the self-test. They exist only to try the page; replace them with your own measurements for the submission.

### Theory

`docs/theory.md` (rendered on the **Theory** tab, and as `docs/theory.pdf` for the report) derives

$$Z_2\,\tilde{\mathbf x}_2 = Z_1\,K_2 R K_1^{-1}\tilde{\mathbf x}_1 + K_2\mathbf t, \qquad \tilde{\mathbf x}_2^\top K_2^{-\top}[\mathbf t]_\times R K_1^{-1}\tilde{\mathbf x}_1 = 0,$$

lists and justifies the assumptions, separates static parameters ($K_1, K_2$, distortion, $R, \mathbf t$) from variables ($P$, pixel coordinates, depths), explains how each is obtained (calibration, stereo calibration, essential-matrix decomposition), and covers triangulation and special cases. `python -m cvcore.stereo_theory` (or **Run the check** in the web app) verifies every equation numerically on a random oblique rig and prints a worked example with all intermediate values.

## 4. Web application

```bash
python -m webapp.app                    # http://127.0.0.1:5000
python -m webapp.app --host 0.0.0.0     # open http://<laptop-ip>:5000 on your phone (same Wi-Fi)
```

The home page lists every assignment module; Module 2 has the four tabs described above. To add a later assignment, create `webapp/moduleN.py` with a Flask Blueprint, register it in `webapp/app.py` and append an entry to `MODULES`.

### Deploying (so the page is reachable from a link)

* **Render.com** (free tier, one click): [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/MYShaikh/Module2) uses `render.yaml` (Docker runtime, free plan). Manually: New → Web Service → connect the GitHub repo → Runtime *Docker* (uses the included `Dockerfile`). Or Runtime *Python* with build command `pip install -r requirements-server.txt && python tests/test_synthetic.py --save-sample` and start command from `Procfile`.
* **Railway / Fly.io / Cloud Run**: deploy the `Dockerfile` as is.
* **PythonAnywhere**: point the WSGI file at `webapp.app:app` and install `requirements-server.txt`.

The app stores the current calibration, uploads and validation log in `data/webapp_state/` (single user; free hosts may wipe it on restart, so export the CSV and calibration JSON).

## 5. Submission checklist

- [ ] GitHub repo public (or shared with the instructor); link in the PDF.
- [ ] `data/calibration.json` from **your** phone, plus a few `data/calib_output/corners_*.jpg` and `undistort_preview.jpg` screenshots in the report.
- [ ] Phone model, image resolution, K, distortion, RMS error in the report.
- [ ] 20 real measurements at > 2 m: `data/validation.csv`, the statistics table and the three plots from `data/validation_report/`.
- [ ] Photos of the setup (tape measure from lens to object).
- [ ] `docs/theory.pdf` appended to the report (typed derivation).
- [ ] Screen recording of the web app: home page → calibrate → measure an object (show the distance, clicks, result) → add to log → validation statistics → theory check.

## 6. Accuracy tips and troubleshooting

* **Board not found**: check that `--cols/--rows` count *inner* corners; avoid glare; the whole board must be visible.
* **Measurement says the image size differs from calibration**: the photo was taken at another resolution or orientation. Same aspect ratio is handled automatically (K is scaled); a rotated photo is refused.
* **Systematic over/under-estimation**: re-measure the square size; lock focus (tap and hold) when taking measurement photos; measure the distance to the lens, not to the phone's back.
* **Edge mismatch warning**: the object is tilted relative to the phone. Re-shoot square-on.
* **Small objects** suffer most from click error at > 2 m; use the magnifier, and photograph at full resolution.
