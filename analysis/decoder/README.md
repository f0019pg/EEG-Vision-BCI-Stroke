# Decoder analyses

These scripts implement the final decoder analysis adopted on 3 November 2026: **88 sessions from six participants**. One calibration recording was excluded after a persistent channel artifact was independently checked. The source recordings, real participant/date manifest, identity mapping, and fitted models are not distributed here. Obtain approved, de-identified recordings and the reviewed manifest through the manuscript's data-access process. The example manifest is synthetic and cannot reproduce the study without these inputs.

## What produces each manuscript result

| Entry point | Purpose | Primary output |
|---|---|---|
| `benchmark.py` | Calibration EEG, trial-grouped five-fold CV, six decoders | Table 2 and Figure 4 session accuracies |
| `recorded_eeg.py` | Same-day calibration models evaluated on recorded rehabilitation EEG | Table 3 balanced accuracy, six-second threshold success and latency |
| `summarize.py` | Verify saved predictions, aggregate included sessions and perform participant-level inference | Tables 2–3, Figure 4 PNG/SVG/PDF, comparison statistics |
| `fast_filter.py` | Batched implementation of the same MNE FIR filters | Checked against scalar MNE in every preprocessing batch |
| `model_components.py`, `eegnet_model.py` | Frozen QC/model definitions | Shared components, no independent data processing |

The acquisition scripts in `../../acquisition` represent the **operational 250-Hz pipeline**. These offline analyses have their own explicitly documented processing settings. Table 3 is an analysis of recorded EEG with models fitted for the reanalysis. It is not a replay of saved deployed model states and does not measure observed physical glove-completion time.

## Environment

`requirements.txt` records the numerical packages used in the validated local environment, Python 3.14.6. It is a provenance pin set, not a claim that every platform has matching binary packages. Install them in an isolated environment and run `smoke_check.py` before analysis. The EEGNet benchmark additionally used **PyTorch 2.14.1+cu130**, CUDA, and a compatible GPU. PyTorch is intentionally not installed by the CPU numerical requirements file; obtain the matching platform build separately. The preserved EEGNet runner requires CUDA and does not silently switch to a different backend. Hardware acquisition has separate, incompletely archived dependencies.

## Inputs and commands

Copy `manifest.example.json` to a private location. Use non-identifying `participant_id` values and positive ordinal `session_id` values. Paths are resolved relative to `--data-root`. `include: false` excludes a session from every stage. Internally, historical result fields `patient` and `day` hold these codes and ordinal IDs; they need not contain patient numbers or dates.

From this directory:

```text
python smoke_check.py
python benchmark.py init --manifest manifest.json --data-root DATA --output benchmark_results
python benchmark.py prepare --manifest manifest.json --data-root DATA --output benchmark_results --index 0
python benchmark.py ml --manifest manifest.json --data-root DATA --output benchmark_results --index 0
python benchmark.py eegnet --manifest manifest.json --data-root DATA --output benchmark_results --index 0
python recorded_eeg.py --manifest manifest.json --data-root DATA --output replay_results --index 0
python summarize.py --manifest manifest.json --data-root DATA --benchmark-results benchmark_results --replay-results replay_results --output manuscript_results
```

Repeat `prepare`, `ml`, `eegnet`, and recorded-EEG analysis for each included index. Omitting `--index` from `recorded_eeg.py` runs all included sessions. Use a fresh output directory when code, manifest, data, or methods change. Intermediate files include signal arrays, fitted models and participant-level predictions and therefore belong in the private analysis workspace, not the public repository.

The XDF stream names are `EGI NetAmp 0` and `Current_state`. The expected EEG has 128 channels sampled at 250 Hz. Raw task markers are 0 = grasp, 1 = release, 2 = rest, 10 = move, and 4 = end. Internally, one is added for MNE event codes. The marker is the stored time origin; it is not relabelled as the acoustic cue onset.

## Preprocessing and calibration integrity

Both analyses retain one-second windows, mirrored padding capped at one window on each side, MNE FIR 60/120-Hz notch filtering followed by 4–35-Hz FIR band-pass filtering, common-average reference and resampling to 128 Hz. **The primary branch crops the actual central signal.** The historical right-mirror crop is computed only as a named diagnostic branch. Neither diagnostic branch is included in the manuscript summary.

Calibration epochs cover the inclusive 0–4 s interval after a stored marker. Each accepted epoch provides 31 one-second windows with starts 0–3 s in 0.1-s steps. The final analysis corrected two reviewed calibration discontinuities using nominal 250-Hz indexing within each continuous recording segment. These exceptions must be declared in `train_gap_indices`, the zero-based first post-gap sample indices, with optional `expected_train_class_epochs` for processed classes `1`, `2`, `3`. Markers within missing recording time and full epochs crossing a segment boundary are rejected. The code verifies the declared gaps against the timestamps. It does not interpolate missing EEG or automatically remap every recording. Independent raw-timing review is required before adding new exceptions.

One final Rest interval required an additional integrity mask. A reviewed override has `marker_sample`, `end_exclusive` and `expected_excluded_windows`. Windows ending after this continuous-segment limit are removed **before** estimating the Rest median/MAD QC thresholds. The actual raw timestamp gap is verified. The approved exceptions and recording-specific values are retained in the private study manifest.

QC rejects windows with robust peak-to-peak z > 6, flat-channel fraction > 0.20, or high/low-frequency power ratio > 2.5. Calibration trials are rejected if fewer than three or fewer than `int(0.2 × total)` windows remain. Benchmark QC median/MAD is fitted using each training fold only, then applied to the corresponding held-out fold. All overlapping windows from one trial remain in one fold. Tangent-space references, standardization, CSP and classifiers are fitted without test labels.

## Table 3 definitions

Primary decision-window **ends** are 0.1–6.0 s after the stored target marker, in 0.1-s steps, capped by the observed task boundary. Windows are one second long, so early windows can contain pre-marker EEG. Grasp ends at the move marker and release ends at the rest marker. Missing or contradictory phase boundaries are logged, not silently treated as failures. Task trials with at most `int(0.4 × selected windows)` surviving QC are not evaluable.

Balanced accuracy is `(target recall + rest specificity) / 2`. Correct Release classification uses **Release** EEG and the Release model. All QC-evaluable trials enter target accuracy, including unsuccessful threshold trials. Rest windows cover the first six seconds of rest, stop at the next phase boundary and obey reviewed recording-integrity exclusions.

Success requires five target predictions accumulated within the eligible six-second interval. An intervening non-target prediction does not reset the count. Success rate uses all evaluable trials; trials with no evaluable windows are counted separately. Latency is the end time of the fifth target prediction and is averaged only over successful trials. It is not physical task completion. The zero-inclusive, fully post-marker and uncapped alternatives are diagnostic sensitivities. The historical reconstruction is retained only for provenance.

## Reporting units and inference

Table 2 first averages five held-out fold accuracies per session. Table 3 first computes each metric per session. Tables report the mean and sample SD over the included sessions, without pooling all EEG windows into one denominator. Inferential Table 2 comparisons average sessions within each participant before Friedman tests and exact paired sign-flip tests. Holm correction covers the ten TS+LR comparisons jointly. Figure 4 shows session distributions; it does not imply 88 independent participants.

Packaging validation reconstructs the final tables and statistics from archived results, checks exact preserved model/QC functions, compares FIR/covariance output with MNE, and checks saved-fold and final Rest-integrity logic. It does not claim that all models were retrained during packaging.
