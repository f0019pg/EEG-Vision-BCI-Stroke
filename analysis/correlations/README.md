# EEG–clinical associations (Figure 10)

Spearman correlations between late-minus-early EEG changes and post-minus-pre clinical changes in the six BCI participants. FMA Section A (0–36) is used in the main analysis and the motor total (0–66) in a sensitivity run.

Inputs: the clinical CSV described in `../clinical/README.md` and `participant_phase_means.npz` from `analysis/longitudinal`. Participant IDs must match between the two.

```bash
python analysis/correlations/export_phase_features.py --input results/longitudinal/participant_phase_means.npz --output results/correlations/participant_ERD_changes.csv
python analysis/correlations/correlation_tests.py --eeg results/correlations/participant_ERD_changes.csv --clinical clinical_long.csv --output-dir results/correlations
python analysis/correlations/plot_correlations.py --input results/correlations/correlations_section_a36_primary.csv --output results/correlations/Figure10.svg
```

Definitions

- EEG features: 0–1.5 s, bands 8–10, 10–12, 12–20 and 20–30 Hz (inclusive), four ROIs, two hemispheres, two tasks.
- Sessions are averaged within participant and phase. Each participant has equal weight.
- p values enumerate all 720 permutations of the six clinical labels, two-sided.
- Benjamini–Hochberg FDR across 320 tests (2 hemispheres × 2 tasks × 4 ROIs × 4 bands × 5 outcomes). Correction within the 16-test families is a sensitivity analysis.

Requires NumPy, pandas and SciPy.
