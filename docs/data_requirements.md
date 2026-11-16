# Data requirements

Keep inputs outside the repository, or in an ignored local `data/` folder. Do not commit patient names, hospital numbers, dates of birth, clinical workbooks or identity-linkage tables.

## Decoder evaluation

Each session requires the calibration XDF and corresponding rehabilitation XDF, plus a manifest with a unique participant key, session key and paths. Use the approved inclusion manifest rather than treating every file in a directory as eligible. The manuscript reports 88 retained sessions. The separate raw recording without confirmed training history must not silently change phase numbering.

The acquisition system recorded 128-channel EEG at 250 Hz, together with task-state markers. Calibration and longitudinal EEG preprocessing differ from the real-time controller. Follow the respective loader and README rather than substituting a generic XDF import or resampling pipeline.

## Longitudinal EEG

Inputs are clean epochs or the established per-session metric caches, with task, time, frequency, channel/ROI and lesion-side metadata. An approved inclusion manifest identifies the cache paths and hashes; reviewed session indices and phase labels are read from the caches themselves. Early, mid and late correspond to session indices 1–5, 6–10 and 11–15 in the adopted analysis. Participant means are calculated before the group summary.

Historical Python pickle caches should only be loaded from a trusted local source. They can execute code during deserialization. Do not download and open arbitrary caches as a substitute for the study inputs.

## Clinical and correlation inputs

Clinical scripts accept deidentified participant-level pre/post values. The source-to-EEG identity mapping stays private. Preserve metric units and distinguish FMA total (0–66) from Section A (0–36). The correlation input must contain all six participants in a defined order shared by the EEG and clinical matrices; it must not rely on coincidentally matching row positions.

For exact schemas and commands, read the README in each analysis folder. Synthetic examples, if supplied, only demonstrate the interface and are never study observations.
