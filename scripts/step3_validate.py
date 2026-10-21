"""
README - scripts/step3_validate.py   (Assignment Step 3: validation & error statistics)
=====================================================================================
Computes error statistics for the validation experiment: >= 20 object
measurements taken from > 2 m, each compared with a ruler/tape ground truth.

Input CSV (one row per measured dimension; the web app's "Export CSV" and
step2_measure.py --log both produce this format):

    id,object,dimension,distance_m,true_cm,measured_cm,image,points,mode,notes
    1,A4 paper,width,2.50,21.0,20.87,IMG_0101.jpg,"1510,1210;2380,1205;...",rect,depth

  measured_cm can be left empty if `points`, `mode`, `distance_m` are present and
  --calib is given: the measurement is then recomputed from the raw clicks, so
  the whole experiment is reproducible from the CSV + calibration.

Usage (from the repo root)
    python scripts/step3_validate.py --csv data/validation.csv
    python scripts/step3_validate.py --csv data/validation.csv --calib data/calibration.json --recompute

Outputs (in --out-dir, default data/validation_report/)
    summary.txt            table of all measurements + summary statistics
    stats.json             same, machine readable
    measured_vs_true.png   scatter with the ideal y = x line
    errors.png             signed error per measurement (cm and %)
    error_hist.png         histogram of relative errors

Statistics: mean error (bias) with 95% CI, std, MAE, RMSE, median/max |error|,
MAPE, counts within 1/2/5 %, and a linear fit measured = a*true + b (R^2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvcore import measurement, validation  # noqa: E402


def recompute(records, calib_path):
    cam0 = measurement.CameraModel.from_dict(json.loads(Path(calib_path).read_text()))
    groups = {}
    for r in records:
        if not r.get("points") or not r.get("distance_m"):
            continue
        key = (r.get("image"), str(r["points"]))
        if key not in groups:
            dtype = r.get("notes") if r.get("notes") in ("depth", "range") else "depth"
            groups[key] = measurement.measure(r["points"], cam0, float(r["distance_m"]),
                                              r.get("mode") or ("rect" if len(r["points"]) == 4 else "line"),
                                              dtype, mc_samples=1)
        m = groups[key]
        dim = r.get("dimension", "")
        r["measured_cm"] = m.get(f"{dim}_cm", m.get("length_cm"))
    return records


def plots(stats, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = stats["rows"]
    t = [r["true_cm"] for r in rows]
    m = [r["measured_cm"] for r in rows]
    e = [r["error_cm"] for r in rows]
    p = [r["rel_error_pct"] for r in rows]
    ids = [str(r["id"]) for r in rows]
    s = stats["summary"]

    fig, ax = plt.subplots(figsize=(6, 6))
    lo, hi = min(t + m) * 0.95, max(t + m) * 1.05
    ax.plot([lo, hi], [lo, hi], "--", color="#888", label="ideal  y = x")
    ax.scatter(t, m, color="#2a6f97", zorder=3, label="measurements")
    ax.set_xlabel("ground truth (cm)"); ax.set_ylabel("measured (cm)")
    ax.set_title(f"Measured vs true  (n={s['n']}, R²={s['fit_r2']:.4f})")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(out / "measured_vs_true.png", dpi=150); plt.close(fig)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a1.bar(ids, e, color=["#c44536" if v > 0 else "#2a6f97" for v in e])
    a1.axhline(s["mean_error_cm"], color="k", lw=1, ls="--", label=f"bias {s['mean_error_cm']:+.2f} cm")
    a1.set_ylabel("error (cm)"); a1.legend(); a1.grid(axis="y", alpha=.3)
    a2.bar(ids, p, color=["#c44536" if v > 0 else "#2a6f97" for v in p])
    a2.set_ylabel("error (%)"); a2.set_xlabel("measurement #"); a2.grid(axis="y", alpha=.3)
    fig.suptitle(f"Signed error per measurement  (MAE {s['mae_cm']:.2f} cm, MAPE {s['mape_pct']:.2f} %)")
    fig.tight_layout(); fig.savefig(out / "errors.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(p, bins=min(12, max(5, len(p) // 2)), color="#2a6f97", edgecolor="white")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("relative error (%)"); ax.set_ylabel("count")
    ax.set_title(f"Relative error distribution (mean {s['mean_rel_error_pct']:+.2f} %, std {s['std_rel_error_pct']:.2f} %)")
    fig.tight_layout(); fig.savefig(out / "error_hist.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--calib", default=str(ROOT / "data" / "calibration.json"))
    ap.add_argument("--recompute", action="store_true", help="recompute measured_cm from points")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "validation_report"))
    a = ap.parse_args()

    records = validation.records_from_csv(Path(a.csv).read_text())
    if a.recompute or any(not r.get("measured_cm") for r in records):
        records = recompute(records, a.calib)
    stats = validation.compute_stats(records)
    if stats["n"] < 20:
        print(f"WARNING: only {stats['n']} valid measurements - the assignment asks for 20.\n")
    far = [r for r in stats["rows"] if r["distance_m"] is not None and r["distance_m"] <= 2.0]
    if far:
        print(f"WARNING: {len(far)} measurement(s) at <= 2 m - the assignment requires > 2 m.\n")

    text = validation.format_summary(stats)
    print(text)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(text + "\n")
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    if stats["n"]:
        plots(stats, out)
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
