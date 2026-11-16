# Manuscript results and code

| Result | Analysis folder | Inputs and main computation |
|---|---|---|
| Table 1 | Clinical source records | Demographics are source-record summaries. This release does not infer allocation, eligibility or selection from outcomes. |
| Table 2 / Figure 4 | `analysis/decoder` | Calibration EEG → corrected preprocessing → five trial-grouped folds → six classifiers → session summaries and participant-level inference |
| Table 3 | `analysis/decoder` | Same-session calibration and rehabilitation EEG → task-specific fitted decoders → balanced accuracy, 6-s threshold success and successful-trial latency |
| Table 4 / Figure 5 | `analysis/clinical` | Deidentified pre/post values → change scores, specified clinical tests, confidence intervals and individual MCID counts |
| Figure 6 | `analysis/longitudinal` | Clean calibration EEG metrics → within-participant phase means → equal-participant group means |
| Figure 7 | `analysis/longitudinal` | Paired phase differences → exact sign-flip cluster statistics over 32 maps |
| Figure 8 | `analysis/longitudinal` | Scalp power topographies. The legacy displayed image and the revised data-driven rendering are explicitly distinguished in that folder. |
| Figure 9 | `analysis/correlations` | Participant Late−Early ERD and clinical Post−Pre changes → Spearman rho → exact permutation p → BH q |
| Figures 1–3 | Figure artwork and study records | System schematic, participant flow and illustrated task protocol; they are not numerical analysis outputs. |
| Vision F1 | External detector evaluation | The evaluation code, weights, labelled test split and output producing the reported F1 were not present in the inspected source archives. See `vision_evaluation.md`. |

## Acquisition is separate from manuscript evaluation

The robotic controller used a 6-s timeout. The no-robot controller is a different experimental variant. Historical console summaries and the old Code05 report are not the final Table 3 analysis. Newly fitting a decoder to each calibration recording does not reconstruct the exact stored classifier used during treatment.

The supplied modules retain numerical definitions from the verified analyses while replacing machine-specific paths with explicit inputs. Renaming a script does not change the provenance of its source. Private source paths and SHA-256 hashes are kept in the authors' local release archive.
