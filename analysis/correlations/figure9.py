"""Figure 9: six-participant exact Spearman tests with explicit FMA definitions.

Primary: Section A (0-36). Sensitivity: total motor score (0-66), replacing
Section A in a separate 320-test family. Inputs are supplied outside the repo.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

HEMISPHERES = ["contra", "ipsi"]
TASKS = ["grasp", "release"]
ROIS = ["Central", "Frontal", "Occipital", "Parietal"]
BANDS = ["HighAlpha", "HighBeta", "LowAlpha", "LowBeta"]
KEYS = ["hem", "task", "roi", "band"]
PERMUTATIONS = np.array(list(itertools.permutations(range(6))), dtype=int)
CLINICAL = [("BBT", "BBT"), ("Grip", "Grip"),
            ("Tip pinch", "Tip_pinch"), ("Lateral pinch", "Lateral_pinch")]


def bh(p):
    values = np.asarray(p, dtype=float)
    order, n = np.argsort(values), len(values)
    result = np.empty(n)
    result[order] = np.clip(np.minimum.accumulate(
        (values[order] * n / np.arange(1, n + 1))[::-1])[::-1], 0, 1)
    if not np.allclose(result, stats.false_discovery_control(values, method="bh"), atol=1e-14, rtol=0):
        raise AssertionError("BH implementation differs from SciPy")
    return result


def read_eeg(path: Path, mode: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"participant": str, "patient": str})
    frame = frame.rename(columns={"patient": "participant", "hemi": "hem",
                                  "hemisphere": "hem", "region": "roi", "freqband": "band"})
    if frame.columns.duplicated().any():
        raise ValueError("Ambiguous aliased EEG columns")
    required = {"participant", *KEYS}
    required |= {"condition", "phase", "value_db"} if mode == "session-band" else {"delta_erd"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Required EEG columns for {mode}: {sorted(required)}")
    for col in ["participant", *KEYS]:
        if frame[col].isna().any():
            raise ValueError(f"Missing EEG {col}")
        frame[col] = frame[col].astype(str).str.strip()
    frame.task = frame.task.str.lower().replace({"grasp_vs_rest": "grasp", "release_vs_rest": "release"})
    frame.roi = frame.roi.str.title()
    frame.hem = frame.hem.str.lower().replace({"ipsilateral": "ipsi", "ipsilesional": "ipsi",
        "affected": "ipsi", "contralateral": "contra", "contralesional": "contra", "unaffected": "contra"})
    if mode == "session-band":
        frame = frame[frame.condition.astype(str).str.strip().str.lower() == "offline"].copy()
        frame.phase = frame.phase.astype(str).str.strip().str.title()
        frame = frame[frame.phase.isin(["Early", "Late"])].copy()
        frame.value_db = pd.to_numeric(frame.value_db, errors="raise")
        if not np.isfinite(frame.value_db).all():
            raise ValueError("Nonfinite source band values")
        frame = frame.groupby(["participant", *KEYS, "phase"]).value_db.mean().unstack("phase").reset_index()
        if not {"Early", "Late"}.issubset(frame.columns) or frame[["Early", "Late"]].isna().any().any():
            raise ValueError("Every participant/feature requires Early and Late measurements")
        frame["delta_erd"] = frame.Late - frame.Early
    frame.delta_erd = pd.to_numeric(frame.delta_erd, errors="raise")
    if not np.isfinite(frame.delta_erd).all() or frame.duplicated(["participant", *KEYS]).any():
        raise ValueError("EEG changes must be finite with exactly one row per participant/feature")
    expected = set(itertools.product(HEMISPHERES, TASKS, ROIS, BANDS))
    if frame.participant.nunique() != 6:
        raise ValueError("The manuscript analysis requires six participants, hence 720 permutations")
    for _, rows in frame.groupby("participant"):
        if set(map(tuple, rows[KEYS].to_numpy())) != expected:
            raise ValueError("Each participant requires all 64 hemisphere/task/ROI/band combinations")
    return frame


def read_clinical(path: Path, ids: list[str], group: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"participant": str})
    needed = {"participant", "group", "metric", "pre", "post"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"Required clinical columns: {sorted(needed)}")
    frame = frame[frame.group == group].copy()
    if set(frame.participant) != set(ids):
        raise ValueError("Selected clinical group must exactly match the six EEG participant IDs")
    wanted = {"FMA Section A", "FMA-UE", *(x[0] for x in CLINICAL)}
    if frame.duplicated(["participant", "metric"]).any() or set(frame.metric) != wanted:
        raise ValueError("Clinical rows must uniquely specify the six required outcomes")
    for col in ["pre", "post"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(frame[col]).all() or (frame[col] < 0).any():
            raise ValueError("Clinical pre/post values must be finite and nonnegative")
    for metric, maximum in [("FMA Section A", 36), ("FMA-UE", 66)]:
        if (frame.loc[frame.metric == metric, ["pre", "post"]] > maximum).any().any():
            raise ValueError(f"Invalid {metric} score (maximum {maximum})")
    frame["change"] = frame.post - frame.pre
    pivot = frame.pivot(index="participant", columns="metric", values="change").loc[ids]
    if pivot.isna().any().any():
        raise ValueError("Incomplete clinical change scores")
    return pivot


def analyze(delta: pd.DataFrame, clinical: pd.DataFrame, fma: str) -> pd.DataFrame:
    ids = sorted(clinical.index)
    fma_spec = ("FMA Section A", "FMA_section_A36") if fma == "section-a36" else ("FMA-UE", "FMA_total66")
    rows = []
    for key, group in delta.groupby(KEYS):
        x = group.set_index("participant").loc[ids, "delta_erd"].to_numpy(float)
        for column, outcome in [fma_spec, *CLINICAL]:
            y = clinical.loc[ids, column].to_numpy(float)
            xr, yr = stats.rankdata(x), stats.rankdata(y)
            xr, yr = xr - xr.mean(), yr - yr.mean()
            denominator = np.linalg.norm(xr) * np.linalg.norm(yr)
            if denominator == 0:
                raise ValueError(f"Constant ranks: {key}/{outcome}")
            rho = float(xr @ yr / denominator)
            rho_scipy, p_asym = stats.spearmanr(x, y)
            if not np.isclose(rho, rho_scipy, atol=1e-14):
                raise AssertionError("Spearman calculation differs from SciPy")
            null = yr[PERMUTATIONS] @ xr / denominator
            extreme = int(np.count_nonzero(np.abs(null) >= abs(rho) - 1e-12))
            rows.append({**dict(zip(KEYS, key)), "outcome": outcome, "rho": rho,
                         "p_asymptotic": float(p_asym), "p_exact": extreme / 720,
                         "extreme_permutations": extreme, "n": 6})
    result = pd.DataFrame(rows)
    if len(result) != 320:
        raise AssertionError("Expected 320 displayed correlations")
    for _, idx in result.groupby(["outcome", "hem", "task"]).groups.items():
        if len(idx) != 16:
            raise AssertionError("Expected 16 tests per sensitivity family")
        result.loc[idx, "q_asymptotic_family16"] = bh(result.loc[idx, "p_asymptotic"])
        result.loc[idx, "q_exact_family16"] = bh(result.loc[idx, "p_exact"])
    result["q_exact_global320"] = bh(result.p_exact)
    result["q_exact_BY_global320"] = stats.false_discovery_control(result.p_exact, method="by")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg", required=True, type=Path)
    parser.add_argument("--eeg-mode", choices=["session-band", "participant-change"], default="participant-change")
    parser.add_argument("--clinical", required=True, type=Path)
    parser.add_argument("--clinical-group", default="BCI")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    delta = read_eeg(args.eeg, args.eeg_mode)
    clinical = read_clinical(args.clinical, sorted(delta.participant.unique()), args.clinical_group)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    delta.to_csv(args.output_dir / "participant_ERD_changes.csv", index=False)
    summary = {"n": 6, "permutations": 720, "p_definition": "fraction with abs(rho_perm) >= abs(rho_observed), tolerance 1e-12",
               "primary_fma": "Section A proximal-arm subscore, 0–36",
               "sensitivity_fma": "Motor total, 0–66; replaces Section A in a separate 320-test family",
               "phase_definition": "Mean supplied offline band values within participant and phase; Late minus Early",
               "scope": "Uses supplied EEG band/change values; does not rerun raw EEG preprocessing or assign sessions to phases",
               "input_sha256": {"eeg": hashlib.sha256(args.eeg.read_bytes()).hexdigest(),
                                  "clinical": hashlib.sha256(args.clinical.read_bytes()).hexdigest()},
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "scipy": scipy.__version__}}
    for score, label in [("section-a36", "section_a36_primary"), ("total66", "total66_sensitivity")]:
        result = analyze(delta, clinical, score)
        result.to_csv(args.output_dir / f"correlations_{label}.csv", index=False)
        summary[label] = {"tests": len(result),
                          "exact_BH_global320_significant": int((result.q_exact_global320 < .05).sum()),
                          "exact_BH_family16_significant": int((result.q_exact_family16 < .05).sum()),
                          "min_p_exact": float(result.p_exact.min()),
                          "min_q_global320": float(result.q_exact_global320.min()),
                          "min_q_family16": float(result.q_exact_family16.min())}
    (args.output_dir / "figure9_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["section_a36_primary", "total66_sensitivity"]}))


if __name__ == "__main__":
    main()
