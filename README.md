# EEG–Vision BCI for hand rehabilitation after stroke

Analysis code for **An intention-driven EEG–vision fusion brain–computer interface for hand rehabilitation in subacute stroke: a non-randomized controlled study**.

This release separates the scripts used to operate the experimental system from the analyses used in the revised manuscript. The study analysed six participants per group selected from twenty enrolled participants. Decoder and longitudinal EEG analyses concern the six participants in the BCI group and the final 88-session inclusion set.

## Start here

1. Read [the result-to-code map](docs/results_code_mapping.md).
2. Choose the analysis-specific environment in [environments](environments/README.md).
3. Prepare the inputs described in each analysis README. Clinical data, EEG recordings, participant linkage tables and trained detector weights are **not included**.
4. Run the relevant command from the repository root. Use explicit input and output paths. Do not run acquisition scripts to reproduce a table.

| Folder | Purpose |
|---|---|
| `acquisition/` | Historical calibration, decoder training and robotic-control procedures; hardware dependent |
| `analysis/decoder/` | Trial-grouped six-classifier benchmarking and evaluation on recorded rehabilitation EEG |
| `analysis/clinical/` | Clinical pre/post summaries, Table 4 tests and Figure 5 |
| `analysis/longitudinal/` | EEG preprocessing, phase summaries, time–frequency maps and participant-level cluster statistics |
| `analysis/correlations/` | Exact-permutation neural–clinical correlations and FMA total-score sensitivity analysis |
| `docs/` | Data requirements, interpretation and reproducibility boundaries |
| `tools/` | Source validation and release checks |

## Scientific conventions

- Calibration benchmarks use trial-grouped folds. Overlapping windows from one trial stay in the same fold.
- Table 3 evaluates newly fitted decoders on recorded rehabilitation EEG. It reports balanced accuracy, five-target-prediction success within a 6-s interval and latency among successful trials. It does not measure physical hand-movement completion.
- Phase summaries average available sessions within each participant before averaging participants. The cache-level reanalysis reads reviewed phase assignments from its input caches. The retained upstream producer sorts cleaned dates; regenerating those caches therefore requires reconciliation of inclusion and phase indexing.
- Figure 7 inference uses 64 participant sign assignments and maximum-cluster correction across 32 maps.
- Figure 9 uses the FMA Section A proximal-arm subscore (0–36), with a total motor score (0–66) sensitivity analysis. All 720 clinical-label permutations are enumerated. BH correction across 320 correlations is primary; correction within 16-test families is sensitivity analysis.

## Scope of verification

See [VALIDATION.md](VALIDATION.md) for the checks performed on this release. A successful syntax or example-input check is not a complete rerun of raw EEG acquisition, clinical source assessment or vision training. Analysis-specific documentation identifies the inputs required and any remaining provenance limits.

## Data access

Study data are not deposited in this code repository. Contact the corresponding authors for access subject to consent and institutional requirements. No public dataset deposit or unrestricted licence is implied by this release. See [data requirements](docs/data_requirements.md).

## Citation and rights

The manuscript bibliographic reference will be added after publication. Authors: SeongHyeon Jo, Jun Ha Jung, Youngjo Song, Jaeseung Jeong and Hyung-Soon Park. The study was conducted at Chungnam National University Hospital.

No new software licence is granted by this cleanup. The previous repository specified that all rights were reserved pending a licence decision. Third-party libraries retain their own licences. Contact the authors before reuse.
