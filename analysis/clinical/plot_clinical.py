"""Create Figure 5 from the same deidentified pre/post values as Table 4.

This is a new reproducible layout, not a pixel-identical copy of the manuscript.
Thin lines are participant pairs; diamonds and error bars show mean +/- sample SD.
No statistical-significance symbols or participant identifiers are displayed.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clinical_analysis import load_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    data = load_input(args.input)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    metrics = [("FMA-UE", "FMA-UE", "Score"), ("BBT", "BBT", "Blocks"),
               ("Grip", "Grip strength", "kg"), ("Tip pinch", "Tip pinch", "kg"),
               ("Lateral pinch", "Lateral pinch", "kg")]
    colors = {"BCI": "#326F91", "Control": "#B57053"}
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8))
    manifest = []
    for panel, (ax, (metric, title, unit)) in enumerate(zip(axes, metrics)):
        for group, x in [("BCI", [0, 1]), ("Control", [2.7, 3.7])]:
            rows = data[(data.group == group) & (data.metric == metric)].sort_values("participant")
            values = rows[["pre", "post"]].to_numpy(float)
            for pair in values:
                ax.plot(x, pair, "o-", color=colors[group], alpha=.28, lw=.8, ms=3)
            mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.errorbar(x, mean, yerr=sd, fmt="D", color=colors[group], ms=5,
                        capsize=3, elinewidth=1.2, zorder=5)
            manifest.append({"metric": metric, "group": group,
                             "pre_mean": float(mean[0]), "post_mean": float(mean[1]),
                             "pre_sd": float(sd[0]), "post_sd": float(sd[1]),
                             "pairs": int(len(values))})
        ax.set_title(title, fontweight="bold", pad=12)
        ax.text(-.18, 1.10, f"({chr(97+panel)})", transform=ax.transAxes,
                fontweight="bold", fontsize=12)
        ax.set_xticks([0, 1, 2.7, 3.7], ["Pre", "Post", "Pre", "Post"])
        ax.text(.19, -.23, "BCI", transform=ax.transAxes, ha="center", color=colors["BCI"])
        ax.text(.81, -.23, "Control", transform=ax.transAxes, ha="center", color=colors["Control"])
        ax.set_ylabel(unit)
        ax.set_xlim(-.45, 4.15)
        ax.grid(axis="y", color="#E7EBED", lw=.6)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=.05, right=.99, bottom=.25, top=.82, wspace=.5)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ["svg", "pdf", "png"]:
        fig.savefig(args.output_dir / f"Figure5_reproducible.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
    (args.output_dir / "figure5_plot_manifest.json").write_text(json.dumps(
        {"layout": "new layout, source values unchanged", "error_bars": "sample SD", "groups": manifest}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
