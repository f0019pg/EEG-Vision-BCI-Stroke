# Decoder analyses (Tables 2–3, Figure 4)

88 sessions from six participants.

| Script | Purpose |
|---|---|
| `benchmark.py` | Calibration EEG, five trial-grouped folds, six classifiers (Table 2, Figure 4) |
| `recorded_eeg.py` | Models fitted on a session's calibration EEG and evaluated on the rehabilitation EEG of that session (Table 3) |
| `summarize.py` | Session summaries, participant-level tests, Figure 4 |
| `fast_filter.py` | Batched MNE FIR filtering |
| `model_components.py`, `eegnet_model.py` | QC and model definitions |

Input: calibration and rehabilitation XDF recordings listed in a manifest (see `manifest.example.json`). Streams `EGI NetAmp 0` and `Current_state`, 128 channels at 250 Hz. Markers: 0 grasp, 1 release, 2 rest, 10 move, 4 end.

```text
python benchmark.py init --manifest manifest.json --data-root DATA --output benchmark_results
python benchmark.py prepare --manifest manifest.json --data-root DATA --output benchmark_results --index 0
python benchmark.py ml --manifest manifest.json --data-root DATA --output benchmark_results --index 0
python benchmark.py eegnet --manifest manifest.json --data-root DATA --output benchmark_results --index 0
python recorded_eeg.py --manifest manifest.json --data-root DATA --output replay_results
python summarize.py --manifest manifest.json --data-root DATA --benchmark-results benchmark_results --replay-results replay_results --output manuscript_results
```

Run `prepare`, `ml` and `eegnet` for each session index. Packages are pinned in `requirements.txt`. EEGNet needs PyTorch with CUDA.

Preprocessing

- 1-s windows, mirror padding, 60/120-Hz notch, 4–35-Hz band-pass, common-average reference, resampling to 128 Hz.
- Calibration windows start 0–3 s after the marker in 0.1-s steps.
- Recording interruptions are declared in the manifest. Epochs that cross an interruption are dropped.
- Windows are rejected at robust peak-to-peak z > 6, flat-channel fraction > 0.20 or high-frequency power ratio > 2.5. In the benchmark, thresholds are fitted on the training folds.
- All windows from one trial stay in one fold.

Table 3

- Decision windows end 0.1–6.0 s after the task marker in 0.1-s steps, up to the end of the active phase. Rest windows come from the first 6 s of rest.
- Balanced accuracy is the mean of target recall and rest specificity.
- Success is five accumulated target predictions within the interval. Non-target predictions do not reset the count. Latency is the end of the window with the fifth target prediction, for successful trials.

Reporting

- Tables give the mean and SD over sessions.
- Classifier comparisons average sessions within participant, then use Friedman tests and exact sign-flip tests with Holm correction over ten comparisons.
