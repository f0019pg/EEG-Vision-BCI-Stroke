"""Export Figure 9 EEG changes from the longitudinal module's phase-mean NPZ.

Figure 9 uses inclusive 0-1.5 s and inclusive frequency-band limits. Figure 8
uses a different 0-2 s summary. This adapter deliberately does not use the
NPZ's topography summaries or reinterpret their time window.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BANDS = {"LowAlpha": (8, 10), "HighAlpha": (10, 12),
         "LowBeta": (12, 20), "HighBeta": (20, 30)}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export(source: Path, target: Path):
    with np.load(source, allow_pickle=False) as data:
        # Load the compressed array once, not once per feature.
        ersp = data["ersp"]
        axes = {key: data[key].astype(str).tolist() for key in
                ["participants", "phases", "tasks", "hemispheres", "rois"]}
        times, freqs = data["times"].astype(float), data["freqs"].astype(float)
    expected_shape = tuple(len(axes[k]) for k in axes) + (len(freqs), len(times))
    if ersp.shape != expected_shape:
        raise ValueError(f"Expected participant/phase/task/hemisphere/ROI/frequency/time axes: {expected_shape}")
    if any(len(set(v)) != len(v) for v in axes.values()):
        raise ValueError("Duplicate labels on an NPZ axis")
    if len(axes["participants"]) != 6 or not {"Early", "Late"}.issubset(axes["phases"]):
        raise ValueError("This manuscript analysis requires six participants and Early/Late phase means")
    if set(axes["tasks"]) != {"Grasp", "Release"} or set(axes["hemispheres"]) != {"Ipsilesional", "Contralesional"}:
        raise ValueError("Unexpected task/hemisphere labels")
    if set(axes["rois"]) != {"Frontal", "Central", "Parietal", "Occipital"}:
        raise ValueError("Unexpected ROI labels")
    if not (np.isfinite(times).all() and np.isfinite(freqs).all()
            and (np.diff(times) > 0).all() and (np.diff(freqs) > 0).all()):
        raise ValueError("Time/frequency coordinates must be finite and strictly increasing")
    tmask = (times >= 0) & (times <= 1.5)
    if not tmask.any() or times[0] > 0 or times[-1] < 1.5:
        raise ValueError("ERSP data do not cover the full Figure 9 interval, 0-1.5 s")
    rows = []
    for pi, participant in enumerate(axes["participants"]):
        for ti, task in enumerate(axes["tasks"]):
            for hi, hem in enumerate(axes["hemispheres"]):
                for ri, roi in enumerate(axes["rois"]):
                    for band, (lo, high) in BANDS.items():
                        fmask = (freqs >= lo) & (freqs <= high)
                        if not fmask.any() or freqs[0] > lo or freqs[-1] < high:
                            raise ValueError(f"ERSP data do not cover {band}")
                        values = {}
                        for phase in ["Early", "Late"]:
                            matrix = ersp[pi, axes["phases"].index(phase), ti, hi, ri]
                            selected = matrix[fmask][:, tmask]
                            # With finite cells and identical grids, averaging the phase
                            # first commutes with averaging each session's band/window.
                            # Missing cells would require original session-level weights.
                            if not np.isfinite(selected).all():
                                raise ValueError("Missing ERSP cells: supply session-band features with documented weights instead")
                            values[phase] = float(np.mean(selected, dtype=np.float64))
                        rows.append({"participant": participant,
                                     "hem": "ipsi" if hem == "Ipsilesional" else "contra",
                                     "task": task.lower(), "roi": roi, "band": band,
                                     **values, "delta_erd": values["Late"] - values["Early"]})
    if len(rows) != 384:
        raise AssertionError("Expected 384 participant-feature changes")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"source_sha256": sha(source), "output_sha256": sha(target),
                "rows": len(rows), "axes": axes, "time_window_seconds_inclusive": [0, 1.5],
                "selected_time_endpoints": [float(times[tmask][0]), float(times[tmask][-1])],
                "time_samples": int(tmask.sum()), "bands_hz_inclusive": BANDS,
                "aggregation": "Equal-session participant phase mean ERSP, mean across selected frequency/time cells, Late minus Early",
                "units": "task-minus-rest log-power ratio in dB, as supplied by the longitudinal pipeline",
                "scope": "Preserves upstream phase assignment and session inclusion. Does not process raw EEG.",
                "floating_point_note": "Averaging phase means before band/window reduction may differ at floating-point precision from averaging exported session scalars.",
                "numpy_version": np.__version__}
    target.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = export(args.input, args.output)
    print(json.dumps({"rows": manifest["rows"], "time_window_seconds": [0, 1.5]}))


if __name__ == "__main__":
    main()
