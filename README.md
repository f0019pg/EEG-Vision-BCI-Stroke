# EEG–vision BCI for hand rehabilitation after stroke

Code for the manuscript "An intention-driven EEG–vision fusion brain–computer interface for hand rehabilitation in subacute stroke: a non-randomized controlled feasibility study".

EEG recordings, clinical scores and trained models are not included. They are available from the corresponding authors on reasonable request.

| Manuscript item | Folder | Computation |
|---|---|---|
| Real-time system | `acquisition/` | Calibration, decoder training and the EEG–vision–glove controller used in the sessions |
| Table 2, Figure 4 | `analysis/decoder/` | Calibration EEG, five trial-grouped folds, six classifiers, participant-level comparison |
| Table 3 | `analysis/decoder/` | Decoders fitted on each session's calibration EEG and evaluated on the rehabilitation EEG of the same session |
| Figure 5, online values in Results 3.2 | `analysis/online/` | Predictions stored by the controller: online recall, specificity, assistance criterion in attempts versus rest |
| Table 4, Figure 6 | `analysis/clinical/` | Pre/post summaries, within- and between-group tests, confidence intervals |
| Figures 7–9 | `analysis/longitudinal/`, `visualization/` | EEG preprocessing, phase averages, time–frequency maps, cluster statistics, topographies |
| Figure 10 | `analysis/correlations/` | Spearman correlations between EEG and clinical changes, exact permutation p values, FDR |

Each analysis folder has its own README with inputs and commands.

## Environments

| Analysis | Versions |
|---|---|
| Decoder benchmark and Table 3 | Python 3.14.6, MNE 1.12.1, pyRiemann 0.12, scikit-learn 1.9.1, SciPy 1.18.0, PyTorch 2.14.1 (EEGNet) |
| Clinical tests, correlations | Python 3.14.6, NumPy 2.5.1, SciPy 1.18.0 |
| Longitudinal EEG | Python 3.12.14, NumPy 2.4.4, SciPy 1.18.0 |
| Controller logs | Python 3.13.18, NumPy 2.5.3 |

## Rights

All rights reserved. Contact the authors before reuse. Third-party libraries keep their own licences.
