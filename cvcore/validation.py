"""
Step 3 - Validation statistics.

Each validation record compares one dimension measured by the vision system
(Step 2) with the ground truth from a ruler / tape measure:

    error           e_i = measured_i - true_i                (cm, signed)
    absolute error |e_i|
    relative error  r_i = e_i / true_i * 100                 (%)

Summary statistics reported
---------------------------
    n                       number of measurements (assignment requires 20)
    mean error (bias)       mean(e)   -> systematic over/under-estimation
    std of error            sample standard deviation of e (precision)
    95% CI of the bias      mean(e) +/- t_{0.975, n-1} * std / sqrt(n)
    MAE, RMSE, median |e|, max |e|
    MAPE                    mean(|r|)
    mean / std of r         signed relative error
    linear fit              measured = a * true + b, with R^2
                            (a != 1 indicates a scale error, e.g. wrong focal
                             length or distance; b != 0 a constant offset, e.g.
                             clicking just outside the object edge)
"""

from __future__ import annotations

import csv
import io
import math
from typing import Iterable

import numpy as np

# Two-sided 95% Student-t critical values, df = 1..30 (fallback when SciPy is absent)
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t_critical_975(df: int) -> float:
    try:
        from scipy.stats import t  # optional
        return float(t.ppf(0.975, df))
    except Exception:
        if df <= 0:
            return float("nan")
        return _T975[df - 1] if df <= 30 else 1.96


FIELDS = ["id", "object", "dimension", "distance_m", "true_cm", "measured_cm",
          "image", "points", "mode", "notes"]


def compute_stats(records: Iterable[dict]) -> dict:
    """Return per-measurement rows and summary statistics."""
    rows = []
    for i, r in enumerate(records, 1):
        try:
            m, t = float(r["measured_cm"]), float(r["true_cm"])
        except (KeyError, TypeError, ValueError):
            continue
        if t == 0:
            continue
        e = m - t
        rows.append({
            "id": r.get("id", i),
            "object": r.get("object", ""),
            "dimension": r.get("dimension", ""),
            "distance_m": float(r["distance_m"]) if r.get("distance_m") not in (None, "") else None,
            "true_cm": t,
            "measured_cm": m,
            "error_cm": e,
            "abs_error_cm": abs(e),
            "rel_error_pct": e / t * 100,
            "abs_rel_error_pct": abs(e) / t * 100,
        })

    n = len(rows)
    out = {"n": n, "rows": rows, "summary": None}
    if n == 0:
        return out

    e = np.array([r["error_cm"] for r in rows])
    ae = np.abs(e)
    rel = np.array([r["rel_error_pct"] for r in rows])
    t_vals = np.array([r["true_cm"] for r in rows])
    m_vals = np.array([r["measured_cm"] for r in rows])

    std = float(np.std(e, ddof=1)) if n > 1 else 0.0
    half = t_critical_975(n - 1) * std / math.sqrt(n) if n > 1 else float("nan")

    if n > 1 and np.ptp(t_vals) > 0:
        a, b = np.polyfit(t_vals, m_vals, 1)
        pred = a * t_vals + b
        ss_res = float(np.sum((m_vals - pred) ** 2))
        ss_tot = float(np.sum((m_vals - m_vals.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        corr = float(np.corrcoef(t_vals, m_vals)[0, 1])
    else:
        a = b = r2 = corr = float("nan")

    out["summary"] = {
        "n": n,
        "mean_error_cm": float(e.mean()),
        "std_error_cm": std,
        "ci95_mean_error_cm": [float(e.mean() - half), float(e.mean() + half)],
        "mae_cm": float(ae.mean()),
        "rmse_cm": float(math.sqrt(np.mean(e ** 2))),
        "median_abs_error_cm": float(np.median(ae)),
        "max_abs_error_cm": float(ae.max()),
        "mape_pct": float(np.mean(np.abs(rel))),
        "mean_rel_error_pct": float(rel.mean()),
        "std_rel_error_pct": float(np.std(rel, ddof=1)) if n > 1 else 0.0,
        "max_abs_rel_error_pct": float(np.abs(rel).max()),
        "within_1pct": int(np.sum(np.abs(rel) <= 1)),
        "within_2pct": int(np.sum(np.abs(rel) <= 2)),
        "within_5pct": int(np.sum(np.abs(rel) <= 5)),
        "fit_slope": float(a), "fit_intercept_cm": float(b), "fit_r2": float(r2),
        "pearson_r": corr,
    }
    return out


# --------------------------------------------------------------------------- #
# CSV helpers (shared by the CLI and the web app)
# --------------------------------------------------------------------------- #
def records_to_csv(records: Iterable[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    for i, r in enumerate(records, 1):
        row = dict(r)
        row.setdefault("id", i)
        if isinstance(row.get("points"), (list, tuple)):
            row["points"] = ";".join(f"{x:.2f},{y:.2f}" for x, y in row["points"])
        w.writerow(row)
    return buf.getvalue()


def parse_points(s: str | None):
    """'x1,y1;x2,y2;...' -> [[x1,y1],[x2,y2],...] (or None)."""
    if not s:
        return None
    pts = []
    for pair in str(s).split(";"):
        pair = pair.strip()
        if pair:
            x, y = pair.split(",")
            pts.append([float(x), float(y)])
    return pts


def records_from_csv(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text))
    recs = []
    for i, row in enumerate(reader, 1):
        row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
        row.setdefault("id", i)
        if row.get("points"):
            row["points"] = parse_points(row["points"])
        recs.append(row)
    return recs


def format_summary(stats: dict) -> str:
    """Human-readable text table of the summary + rows (for the CLI / report)."""
    s = stats["summary"]
    if not s:
        return "No valid measurements."
    lines = [
        f"{'#':>3} {'object':<22} {'dim':<8} {'Z(m)':>6} {'true':>8} {'meas':>8} {'err':>7} {'err%':>7}",
        "-" * 78,
    ]
    for r in stats["rows"]:
        z = f"{r['distance_m']:.2f}" if r["distance_m"] is not None else "-"
        lines.append(
            f"{str(r['id']):>3} {str(r['object'])[:22]:<22} {str(r['dimension'])[:8]:<8} {z:>6} "
            f"{r['true_cm']:8.2f} {r['measured_cm']:8.2f} {r['error_cm']:+7.2f} {r['rel_error_pct']:+7.2f}"
        )
    lo, hi = s["ci95_mean_error_cm"]
    lines += [
        "-" * 78,
        f"n                      : {s['n']}",
        f"Mean error (bias)      : {s['mean_error_cm']:+.3f} cm   95% CI [{lo:+.3f}, {hi:+.3f}]",
        f"Std of error           : {s['std_error_cm']:.3f} cm",
        f"MAE                    : {s['mae_cm']:.3f} cm",
        f"RMSE                   : {s['rmse_cm']:.3f} cm",
        f"Median |error|         : {s['median_abs_error_cm']:.3f} cm",
        f"Max |error|            : {s['max_abs_error_cm']:.3f} cm",
        f"MAPE                   : {s['mape_pct']:.2f} %",
        f"Mean rel. error        : {s['mean_rel_error_pct']:+.2f} % (std {s['std_rel_error_pct']:.2f} %)",
        f"Within 1% / 2% / 5%    : {s['within_1pct']} / {s['within_2pct']} / {s['within_5pct']} of {s['n']}",
        f"Fit measured=a*true+b  : a={s['fit_slope']:.4f}, b={s['fit_intercept_cm']:+.3f} cm, R^2={s['fit_r2']:.5f}",
    ]
    return "\n".join(lines)
