# Figure 9: EEG–clinical change associations

The primary analysis correlates participant-level late-minus-early EEG changes with clinical post-minus-pre changes in six BCI participants. FMA **Section A (0–36)** is primary. The **motor total (0–66)** replaces Section A in a separate sensitivity run, not as a sixth outcome added to the primary family.

## Inputs

Use the deidentified long clinical CSV described in `../clinical/README.md`. Its BCI IDs must exactly match the EEG IDs. Both FMA outcomes must be supplied explicitly. The analysis has no hardcoded participant IDs and never infers identity from age, sex, outcomes or filenames.

Two EEG input formats are supported:

1. `participant-change`: one row per participant × hemisphere × task × ROI × band, with columns `participant,hem,task,roi,band,delta_erd`. `patient` is accepted as an alias for `participant` to read the frozen production-derived file. This format must contain 384 rows, covering all 64 feature combinations for six participants.
2. `session-band`: columns `participant,hem,task,roi,band,condition,phase,value_db`. The program retains `offline` rows and `Early`/`Late` phases, averages the supplied rows within each participant/feature/phase, then calculates Late minus Early. It preserves the production aggregation and does not assign dates to phases or rerun raw EEG preprocessing. The supplier must document each row's session/measurement unit and prevent unintended duplicated measurements.

Required feature labels are `ipsi`/`contra`, `grasp`/`release`, `Frontal`/`Central`/`Parietal`/`Occipital`, and `LowAlpha`/`HighAlpha`/`LowBeta`/`HighBeta`. Common hemisphere aliases and `grasp_vs_rest`/`release_vs_rest` are normalized. No missing participants, incomplete grids, nonfinite values, duplicate change rows or constant-rank correlations are silently dropped.

## Run

The connected route uses `participant_phase_means.npz` from `analysis/longitudinal`:

```bash
python analysis/correlations/export_phase_features.py --input /private/results/longitudinal/participant_phase_means.npz --output /private/results/figure9/participant_ERD_changes.csv
python analysis/correlations/figure9.py --eeg /private/results/figure9/participant_ERD_changes.csv --clinical /private/clinical_long.csv --output-dir /private/results/figure9
python analysis/correlations/render_figure9.py --input /private/results/figure9/correlations_section_a36_primary.csv --output /private/results/figure9/Figure9.svg
```

Figure 9 uses **0–1.5 s inclusive**, with inclusive 8–10, 10–12, 12–20 and 20–30 Hz bands. This reproduces the source session-band export definition. The Figure 8 topographic summary uses **0–2 s** and must not be substituted. The adapter uses the full ERSP array and metadata, not the NPZ's precomputed topography array. It preserves the upstream 88-session scope and phase assignments when used with the verified manuscript cache pipeline.

Each participant contributes equally to the six-participant correlation; within each participant/phase, sessions contribute equally. The adapter averages frequency/time cells from participant phase means. On finite, identical grids this gives the same mathematical quantity as the original session-band export followed by phase averaging. The verified data differed by at most 0.000000352 dB due to floating-point reduction order, with identical participant ranks and exact correlation results. Missing ERSP cells are rejected because unequal missing-cell weights would require the session-level route instead.

Alternatively, use a documented existing production-derived feature CSV:

```bash
python analysis/correlations/figure9.py --eeg /private/participant_ERD_changes.csv --eeg-mode participant-change --clinical /private/clinical_long.csv --output-dir /private/results/figure9
python analysis/correlations/render_figure9.py --input /private/results/figure9/correlations_section_a36_primary.csv --output /private/results/figure9/Figure9.svg
```

Use `--eeg-mode session-band` for a session-band CSV. Use the total66 sensitivity CSV to render a separately labeled sensitivity heatmap. NumPy, pandas and SciPy are required for analysis; the SVG renderer uses only Python's standard library.

## Exact inference

Spearman rho is Pearson correlation of average ranks. For each cell, all **720 labeled permutations** of the six clinical participant labels are enumerated, including permutations that repeat the same rank ordering when clinical values tie. The two-sided p value is the proportion with `abs(rho_permuted) >= abs(rho_observed)`, allowing a `1e-12` numerical comparison tolerance. No Monte Carlo approximation or extra plus-one adjustment is used for this complete enumeration.

Primary Benjamini–Hochberg FDR correction covers **320 tests** = 2 hemispheres × 2 tasks × 4 ROIs × 4 bands × 5 outcomes. Separate original-family sensitivities correct 16 tests per outcome × hemisphere × task. Benjamini–Yekutieli across 320 and asymptotic p/FDR columns are diagnostics, not alternative primary decisions. Exact p values assume exchangeable independent participants under the null of independence; permutation enumeration does not repair selection bias or turn correlations into causal mechanisms.

The latest confirmed clinical inputs replace the earlier provisional FMA values. The public code bundles no clinical inputs, frozen EEG values or hospital mappings. In the verified source-based run, neither Section A nor total66 produced significant correlations after global320 or original-family16 BH correction. This statement describes that supplied dataset and is not a hardcoded expected conclusion in the calculation.

The renderer preserves the confirmed heatmap layout and color interpolation. It emits 320 cell values/colors in an adjacent manifest for verification, and keeps all SVG labels editable. Colors encode rho on −1 to +1; no significance symbols are added. Fonts can differ across machines. Input/output hashes and package versions are recorded by the analysis. The connected route starts from cached ERSP data through the longitudinal module; neither this adapter nor the frozen-feature validation reruns raw EEG preprocessing.
