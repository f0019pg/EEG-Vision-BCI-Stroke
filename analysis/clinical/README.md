# Clinical outcomes and Figure 5

This module reproduces the clinical summaries checked against the author-confirmed source workbook. It does not select participants or include clinical data. The historical clinical script was not recovered. `manuscript_test_policy.json` explicitly reconstructs the tests corresponding to the reported Table 4 p values; this provenance limitation remains part of the output.

## Input

Supply a UTF-8 CSV outside the repository with exactly these columns:

| Column | Definition |
|---|---|
| `participant` | Deidentified ID; unique across the two groups |
| `group` | `BCI` or `Control` |
| `metric` | `FMA-UE`, `BBT`, `Grip`, `Tip pinch`, `Lateral pinch`, or `FMA Section A` |
| `pre`, `post` | Numeric measurements before and after intervention |

The manuscript cohort has six explicitly selected participants per group and one row per participant/outcome. FMA-UE is the 0–66 motor total; Section A is the separate 0–36 proximal-arm subscore. Grip and pinch use kg; BBT uses blocks. Do not substitute missing scores with zero. The program rejects incomplete, duplicated or nonfinite inputs. It derives change as post minus pre.

Only the selected analysis cohort belongs in this input. The script cannot establish eligibility or reconstruct allocation from outcomes. Keep recruitment records, hospital identifiers, names, dates of birth and the source-workbook mapping outside the public repository.

## Run

From the repository root:

```bash
python analysis/clinical/clinical_analysis.py --input /private/clinical_long.csv --output-dir /private/results/clinical
python analysis/clinical/plot_clinical.py --input /private/clinical_long.csv --output-dir /private/results/clinical
```

Dependencies: NumPy, pandas, SciPy with `PermutationMethod` support, and Matplotlib for plotting. The numerical verification used Python 3.14.6, NumPy 2.5.1, pandas 3.0.5 and SciPy 1.18.0. Runtime versions and input hashes are recorded in the output. Test the environment before claiming equivalent results on another version.

## Statistics and outputs

- Means and sample SDs (`ddof=1`) are calculated for pre, post and paired changes.
- Shapiro–Wilk examines change scores. The program reports paired t and Wilcoxon candidates for transparency; it uses the explicit policy for the Table 4 p column, not the most favorable candidate.
- Wilcoxon uses two-sided tests, `zero_method='wilcox'`, and no continuity correction. The supplied policy retains the reconstructed exact/asymptotic choices. Modern SciPy `auto` is diagnostic only and must not silently replace that policy.
- Reported FMA-UE/BBT between-group comparisons use the asymptotic Mann–Whitney test with continuity correction. Welch CIs estimate the difference of mean changes and are labeled separately from rank-test p values. Other between-group tests are diagnostic outputs.
- Exact signed-rank permutation sensitivities are provided for non-normal primary change scores, with changes rounded to eight decimal places as in the verified script. Exact independent-label permutation sensitivities for FMA-UE/BBT enumerate all 924 partitions of 12 participants into two groups of six.
- MCID counts at thresholds of 9 and 10 are individual counts, not inferences from a group mean. These outputs do not select the applicable clinical threshold for the reader.

`clinical_results.json` contains the complete calculations and provenance. `table4_summary.csv` contains the five primary outcomes for both groups. `between_group_changes.csv` contains mean-change contrasts, confidence intervals and diagnostic tests. Outputs can contain sensitive study-derived information and should remain outside the public repository unless separately approved for release.

Figure 5 exports editable-text SVG, vector PDF and 300-dpi PNG. Its paired lines show participants without ID labels; diamonds and error bars show mean ± sample SD. It is a new layout using the same clinical values, not a pixel-identical reconstruction of the previous figure. No significance symbols are added.
