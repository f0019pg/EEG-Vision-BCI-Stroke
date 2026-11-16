"""Reproduce clinical summaries from an explicitly selected, deidentified cohort.

The historical clinical analysis script was not recovered. The accompanying
policy reconstructs the reported tests; exact permutation tests are separate
sensitivity analyses. No participant selection is performed by this program.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

OUTCOMES = ["FMA-UE", "BBT", "Grip", "Tip pinch", "Lateral pinch", "FMA Section A"]
GROUPS = ["BCI", "Control"]


def load_input(path: Path, expected_n: int = 6) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"participant": str})
    required = {"participant", "group", "metric", "pre", "post"}
    if not required.issubset(data.columns):
        raise ValueError(f"Required CSV columns: {sorted(required)}")
    data = data[list(sorted(required))].copy()
    for col in ["participant", "group", "metric"]:
        if data[col].isna().any():
            raise ValueError(f"Missing {col}")
        data[col] = data[col].str.strip()
        if data[col].eq("").any():
            raise ValueError(f"Empty {col}")
    if set(data.group) != set(GROUPS) or set(data.metric) != set(OUTCOMES):
        raise ValueError(f"Expected groups {GROUPS} and metrics {OUTCOMES}")
    if data.duplicated(["participant", "metric"]).any():
        raise ValueError("Duplicate participant/outcome or participant in both groups")
    for col in ["pre", "post"]:
        data[col] = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(data[col]).all() or (data[col] < 0).any():
            raise ValueError(f"{col} must contain finite, nonnegative values")
    for metric, maximum in [("FMA-UE", 66), ("FMA Section A", 36)]:
        if (data.loc[data.metric.eq(metric), ["pre", "post"]] > maximum).any().any():
            raise ValueError(f"{metric} exceeds its {maximum}-point scale")
    for group in GROUPS:
        subset = data[data.group.eq(group)]
        if subset.participant.nunique() != expected_n:
            raise ValueError(f"{group}: expected {expected_n} explicitly selected participants")
        for _, rows in subset.groupby("participant"):
            if set(rows.metric) != set(OUTCOMES):
                raise ValueError("Each participant requires all six outcomes")
    data["change"] = data.post - data.pre
    return data


def analyze(data: pd.DataFrame, policy: dict) -> dict:
    within, between, mcid = [], [], {}
    for group in GROUPS:
        for metric in OUTCOMES:
            rows = data[(data.group == group) & (data.metric == metric)].sort_values("participant")
            pre, post = rows.pre.to_numpy(float), rows.post.to_numpy(float)
            delta = post - pre
            if np.ptp(delta) == 0:
                raise ValueError(f"Constant change scores for {group}/{metric}; review test applicability")
            summaries = [float(v) for a in [pre, post, delta] for v in [a.mean(), a.std(ddof=1)]]
            candidates = {"paired_t": float(stats.ttest_rel(post, pre).pvalue)}
            for method in ["asymptotic", "exact", "auto"]:
                candidates[f"wilcoxon_{method}"] = float(stats.wilcoxon(
                    delta, alternative="two-sided", method=method,
                    zero_method="wilcox", correction=False).pvalue)
            test = policy["within"].get(group, {}).get(metric)
            if test is not None and test not in candidates:
                raise ValueError(f"Unsupported test policy: {test}")
            within.append({"group": group, "metric": metric, "n": len(rows),
                           "summary": summaries,
                           "shapiro_change_p": float(stats.shapiro(delta).pvalue),
                           "p_candidates": candidates, "primary_test": test,
                           "primary_p": candidates.get(test)})
    for metric in OUTCOMES:
        a = data[(data.group == "BCI") & (data.metric == metric)].sort_values("participant").change.to_numpy(float)
        b = data[(data.group == "Control") & (data.metric == metric)].sort_values("participant").change.to_numpy(float)
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        difference = a.mean() - b.mean()
        margin = stats.t.ppf(0.975, df) * se
        between.append({"metric": metric, "difference": float(difference),
                        "welch_ci95": [float(difference - margin), float(difference + margin)],
                        "welch_df": float(df),
                        "welch_p": float(stats.ttest_ind(a, b, equal_var=False).pvalue),
                        "pooled_t_p": float(stats.ttest_ind(a, b, equal_var=True).pvalue),
                        "mannwhitney_asymptotic_p": float(stats.mannwhitneyu(
                            a, b, alternative="two-sided", method="asymptotic", use_continuity=True).pvalue),
                        "mannwhitney_exact_p": float(stats.mannwhitneyu(
                            a, b, alternative="two-sided", method="exact").pvalue)})
        selected = policy.get("between", {}).get(metric)
        if selected is not None and selected not in between[-1]:
            raise ValueError(f"Unsupported between-group policy: {selected}")
        between[-1]["primary_test"] = selected
        between[-1]["primary_p"] = between[-1].get(selected)
    for group in GROUPS:
        changes = data[(data.group == group) & (data.metric == "FMA-UE")].change
        mcid[group] = {str(t): int((changes >= t).sum()) for t in [9, 10]}
    exact_within = []
    for item in within:
        if item["metric"] == "FMA Section A" or item["shapiro_change_p"] >= 0.05:
            continue
        delta = data[(data.group == item["group"]) & (data.metric == item["metric"])].sort_values("participant").change.to_numpy(float)
        # Preserve the production sensitivity check's rounding to avoid false ties.
        p = float(stats.wilcoxon(np.round(delta, 8), alternative="two-sided",
                                zero_method="wilcox", correction=False,
                                method=stats.PermutationMethod(n_resamples=np.inf)).pvalue)
        exact_within.append({"group": item["group"], "metric": item["metric"],
                             "p_exact_sign_permutation": p,
                             "p_normal_approximation": item["p_candidates"]["wilcoxon_asymptotic"],
                             "significance_same_as_reported": bool((p < 0.05) == (item["primary_p"] < 0.05))})
    exact_between = []
    for metric in ["FMA-UE", "BBT"]:
        a = data[(data.group == "BCI") & (data.metric == metric)].sort_values("participant").change.to_numpy(float)
        b = data[(data.group == "Control") & (data.metric == metric)].sort_values("participant").change.to_numpy(float)
        p = float(stats.mannwhitneyu(a, b, alternative="two-sided",
                                   method=stats.PermutationMethod(n_resamples=np.inf)).pvalue)
        exact_between.append({"metric": metric, "p_exact_label_permutation": p,
                              "partitions": 924, "significant": bool(p < 0.05)})
    return {"within": within, "between": between, "MCID_counts": mcid,
            "exact_sensitivity": {"within": exact_within, "between": exact_between}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("manuscript_test_policy.json"))
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    data = load_input(args.input)
    result = analyze(data, policy)
    result["provenance"] = {"input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                            "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
                            "historical_script_recovered": False,
                            "note": policy["provenance_note"],
                            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                         "pandas": pd.__version__, "scipy": scipy.__version__}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "clinical_results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    table = []
    for row in result["within"]:
        if row["metric"] == "FMA Section A":
            continue
        item = {k: row[k] for k in ["group", "metric", "n", "primary_test", "primary_p"]}
        item.update(dict(zip(["pre_mean", "pre_sd", "post_mean", "post_sd", "change_mean", "change_sd"], row["summary"])))
        table.append(item)
    pd.DataFrame(table).to_csv(args.output_dir / "table4_summary.csv", index=False)
    pd.DataFrame(result["between"]).to_csv(args.output_dir / "between_group_changes.csv", index=False)
    print(json.dumps({"participants": int(data.participant.nunique()), "table4_rows": len(table),
                      "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
