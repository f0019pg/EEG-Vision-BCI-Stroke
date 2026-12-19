# Clinical outcomes (Table 4, Figure 6)

Input: a CSV with one row per participant and outcome.

| Column | Definition |
|---|---|
| `participant` | Deidentified ID, unique across groups |
| `group` | `BCI` or `Control` |
| `metric` | `FMA-UE`, `BBT`, `Grip`, `Tip pinch`, `Lateral pinch` or `FMA Section A` |
| `pre`, `post` | Values before and after the intervention |

FMA-UE is the 0–66 motor total and Section A the 0–36 proximal-arm subscore. Grip and pinch are in kg, BBT in blocks. Change is post minus pre.

```bash
python analysis/clinical/clinical_analysis.py --input clinical_long.csv --output-dir results/clinical
python analysis/clinical/plot_clinical.py --input clinical_long.csv --output-dir results/clinical
```

Statistics

- Mean and sample SD for pre, post and change.
- Shapiro–Wilk on change scores. Within-group test per outcome as listed in `manuscript_test_policy.json` (paired t or Wilcoxon signed-rank, two-sided, `zero_method='wilcox'`, no continuity correction).
- Between-group FMA-UE and BBT: Mann–Whitney U, normal approximation with continuity correction. Welch 95% CI for the difference in mean change.
- Exact sign and label permutation results as sensitivity analyses.
- Number of participants reaching 9 and 10 FMA-UE points.

Outputs: `clinical_results.json`, `table4_summary.csv`, `between_group_changes.csv`, and the figure as SVG, PDF and PNG.

Requires NumPy, pandas, SciPy and Matplotlib.
