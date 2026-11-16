"""Render the confirmed Figure 9 layout as an editable SVG with a cell manifest.

The color scale represents Spearman rho, not significance. No stars are drawn.
SVG text remains text; availability of Arial affects typography, not values.
"""
import argparse
import csv
import html
import json
from pathlib import Path


def color(value):
    zero, endpoint = [248, 248, 246], ([49, 105, 151] if value < 0 else [181, 83, 51])
    # Equivalent to JavaScript Math.round for these nonnegative RGB channels.
    return "#" + "".join(f"{int(a + (b-a)*abs(value) + .5):02x}" for a, b in zip(zero, endpoint))


def render(rows):
    if len(rows) != 320:
        raise ValueError("Expected one complete 320-cell correlation family")
    fma = {r["outcome"] for r in rows if r["outcome"].startswith("FMA_")}
    if len(fma) != 1 or not fma.issubset({"FMA_section_A36", "FMA_total66"}):
        raise ValueError("Specify one explicit FMA score definition")
    fma = fma.pop()
    outcomes = [(fma, "ΔFMA proximal" if fma == "FMA_section_A36" else "ΔFMA total"),
                ("BBT", "ΔBBT"), ("Grip", "ΔGrip"),
                ("Tip_pinch", "ΔTip pinch"), ("Lateral_pinch", "ΔLateral pinch")]
    lookup = {}
    for row in rows:
        key = tuple(row[k] for k in ["hem", "task", "roi", "band", "outcome"])
        if key in lookup:
            raise ValueError("Duplicate plotted cell")
        rho = float(row["rho"])
        if not -1 <= rho <= 1:
            raise ValueError("Invalid correlation coefficient")
        lookup[key] = rho
    ink, muted, rule = "#26343C", "#596971", "#D8DFE2"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="5400" height="3314" viewBox="0 0 1800 1104.6666667">',
           '<rect width="1800" height="1104.6666667" fill="white"/>']
    def text(label, x, y, w, h, size=29, bold=False, fill=ink, align="left"):
        anchor = "middle" if align == "center" else "start"
        xx = x+w/2 if align == "center" else x
        svg.append(f'<text x="{xx}" y="{y+h/2+size*.35}" font-family="Arial" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{fill}" text-anchor="{anchor}">{html.escape(label)}</text>')
    def rect(x, y, w, h, fill, title=""):
        title = f"<title>{html.escape(title)}</title>" if title else ""
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}">{title}</rect>')
    starts, cw, rh, gap, block_w = [270, 1040], 40, 54, 18, 694
    records = []
    for hi, heading in enumerate(["Ipsilesional", "Contralesional"]):
        text(heading, starts[hi], 42, block_w, 48, 38, True, align="center")
        rect(starts[hi], 105, block_w, 2, rule)
    for ti, task in enumerate(["grasp", "release"]):
        y = 243 if ti == 0 else 699
        text("(a)  Grasp" if ti == 0 else "(b)  Release", 46, y-117, 255, 55, 10*1800/441.75, True)
        for ci, (_, label) in enumerate(outcomes):
            text(label, 46, y+ci*rh, 213, rh)
        for hi, hem in enumerate(["ipsi", "contra"]):
            for ri, roi in enumerate(["Frontal", "Central", "Parietal", "Occipital"]):
                x = starts[hi]+ri*(4*cw+gap)
                text(roi, x, y-106, 4*cw, 39, 29, True, align="center")
                rect(x, y-60, 4*cw, 1.2, rule)
                for bi, abbr in enumerate(["Lα", "Hα", "Lβ", "Hβ"]):
                    text(abbr, x+bi*cw, y-48, cw, 34, 25, False, muted, "center")
                for ci, (outcome, _) in enumerate(outcomes):
                    for bi, band in enumerate(["LowAlpha", "HighAlpha", "LowBeta", "HighBeta"]):
                        key = (hem, task, roi, band, outcome)
                        rho = lookup[key]
                        fill = color(rho)
                        rect(x+bi*cw, y+ci*rh, cw-1.1, rh-1.1, fill, "|".join(key)+f"; rho={rho}")
                        records.append({"hem": hem, "task": task, "roi": roi, "band": band,
                                        "outcome": outcome, "rho": rho, "fill": fill})
    text("Spearman ρ", 46, 1021, 215, 42, 29, True)
    lx, ly, lw, lh = 275, 1030, 390, 20
    for i in range(200):
        rect(lx+i*lw/200, ly, lw/200+.1, lh, color(-1+2*i/199))
    for value, label in [(-1, "−1"), (-.5, "−0.5"), (0, "0"), (.5, "+0.5"), (1, "+1")]:
        text(label, lx+(value+1)/2*lw-31, ly+25, 62, 31, 24, False, muted, "center")
    text("Lα  Low alpha     Hα  High alpha     Lβ  Low beta     Hβ  High beta", 760, 1022, 994, 40, 26, False, muted)
    svg.append("</svg>")
    return "\n".join(svg), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="SVG filename")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".svg":
        parser.error("--output must end in .svg")
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    svg, records = render(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8")
    args.output.with_suffix(".manifest.json").write_text(json.dumps(
        {"cell_count": len(records), "color_limits": [-1, 1], "significance_symbols": False,
         "records": records}, indent=2), encoding="utf-8")
    print(json.dumps({"cells": len(records), "output": str(args.output)}))


if __name__ == "__main__":
    main()
