"""
README - scripts/make_checkerboard.py
=====================================
Generates a printable calibration checkerboard (PDF + PNG, A4 or Letter, 300 dpi).

Usage (from the repo root):
    python scripts/make_checkerboard.py                      # 10x7 squares of 25 mm on A4
    python scripts/make_checkerboard.py --squares 10 7 --square-mm 25 --paper letter

Output: data/checkerboard_<cols>x<rows>_<mm>mm_<paper>.pdf / .png

IMPORTANT
  * Print at 100% / "actual size" (disable "fit to page").
  * After printing, MEASURE one square (better: 8 squares and divide by 8) with a
    ruler and use that value as --square-mm during calibration.
  * The calibration scripts want INNER corners = squares - 1, e.g. a board of
    10 x 7 squares has 9 x 6 inner corners.
  * Tape the print to something flat and rigid (clipboard, cardboard, a book).
    A wavy sheet is the most common cause of a bad calibration.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

PAPER_MM = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--squares", nargs=2, type=int, default=[10, 7], metavar=("COLS", "ROWS"),
                    help="number of SQUARES (not corners) across and down")
    ap.add_argument("--square-mm", type=float, default=25.0, help="square side length in mm")
    ap.add_argument("--paper", choices=PAPER_MM, default="a4")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    a = ap.parse_args()

    cols, rows = a.squares
    pw, ph = PAPER_MM[a.paper]
    if cols > rows:  # landscape board on landscape page
        pw, ph = ph, pw
    if cols * a.square_mm > pw - 20 or rows * a.square_mm > ph - 20:
        raise SystemExit("Board does not fit on the page with 10 mm margins; reduce --square-mm.")

    px = lambda mm: int(round(mm / 25.4 * a.dpi))
    img = Image.new("L", (px(pw), px(ph)), 255)
    d = ImageDraw.Draw(img)
    ox, oy = (pw - cols * a.square_mm) / 2, (ph - rows * a.square_mm) / 2
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0, y0 = ox + c * a.square_mm, oy + r * a.square_mm
                d.rectangle([px(x0), px(y0), px(x0 + a.square_mm) - 1, px(y0 + a.square_mm) - 1], fill=0)
    d.text((px(ox), px(oy + rows * a.square_mm + 3)),
           f"{cols}x{rows} squares, {cols-1}x{rows-1} inner corners, square = {a.square_mm} mm "
           f"(verify with a ruler). Print at 100% scale.", fill=0)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"checkerboard_{cols}x{rows}_{a.square_mm:g}mm_{a.paper}"
    img.save(stem.with_suffix(".png"), dpi=(a.dpi, a.dpi))
    img.convert("RGB").save(stem.with_suffix(".pdf"), resolution=a.dpi)
    print(f"Wrote {stem}.pdf and .png  ->  use --cols {cols-1} --rows {rows-1} --square-mm {a.square_mm}")


if __name__ == "__main__":
    main()
