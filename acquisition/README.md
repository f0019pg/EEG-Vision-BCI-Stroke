# Acquisition and operational preprocessing

This folder contains portable copies of the hospital Python acquisition/controller code. The originals were preserved. These scripts are provided as implementation provenance; the hardware workflow was **not** executed or prospectively validated while preparing this release.

| Original stage / public entry point | Role | Timing / distinction |
|---|---|---|
| Code01_CollectingData.py | Auditory calibration sequence and LSL markers | Four-second calibration epochs; XDF recording is performed separately with LabRecorder |
| Code02_TrainModel_riemann_trainedWhole.py | Train grasp/rest and release/rest models on a calibration XDF | 250 Hz; one-second windows starting 0.6–2.4 s after the recorded marker in 0.2-s steps; grouped CV selects 7–35, 4–35 or 4–50 Hz |
| Code03_BCI_RealTime_norobot_usingModelTrainedWhole.py | EEG-only real-time test without robot assistance | **Four-second** active test timeout; not the robot rehabilitation controller |
| Code04_BCI_RealTime_withRobot_usingModelTrainedWhole.py | EEG, vision and robotic-glove integration | **Six-second** active timeout and six-second rest interval; 250 Hz, one-second window, 0.1-s update |
| Code05_Print_Rehab_Results.py | Summarize saved online predictions and timeout flags | Task/rest balanced accuracy; distinct from the final Table 3 recorded-EEG reanalysis |
| preprocessing_pipeline.py | Operational calibration preprocessing | Repeated-window padding, IIR band-pass, FIR notch, central crop |
| rt_preprocessing_pipeline.py | Operational real-time preprocessing and OAS covariance | Same 250-Hz operational family; no offline 128-Hz resampling or common-average-reference substitution |

The alternative `Code02_TrainModel_CV.py`, MATLAB drafts and older analysis copies are not promoted as the final workflow. `Code02_TrainModel_riemann_trainedWhole.py` supplies the full-calibration models used by the Code03/04 interfaces. The `0.6 s` calibration start is measured from the stored marker. No unverified physiological rationale or cue-duration explanation is assigned to it.

## Configuration

Every entry point supports `--help` without connecting to an EEG or robot stream. Provide `--data-root` for folders `audio`, `Model_trained`, `exp_parameter`, and `result_realtime`, as applicable. Use a non-identifying `--session-label`, not a patient name. Cue audio files, XDF recordings, robot drivers, vision modules and fitted participant models are not included.

```text
python Code01_CollectingData.py --data-root DATA
python Code02_TrainModel_riemann_trainedWhole.py --data-root DATA --input-xdf calibration.xdf --session-label P001_S01
python Code04_BCI_RealTime_withRobot_usingModelTrainedWhole.py --data-root DATA --session-label P001_S01 --grasp-model grasp.pkl --release-model release.pkl --grasp-metadata grasp_meta.npz --release-metadata release_meta.npz
python Code05_Print_Rehab_Results.py --rehab-results rehabilitation_outputs.npz --output online_log_summary.json
```

Code03 accepts the same model/metadata arguments as Code04. Models and metadata must be the matching pair from calibration. The original Code04 Release metadata path contained an incomplete filename with a space. The portable version replaces filename inference with an explicit required argument; it does not change the classifier, controller thresholds or timeout. The Code05 wrapper allows either result file independently and reports missing-class accuracy as null rather than dividing by zero. Its valid-data formulas match the original.

Live external LSL streams retain their original names, including `EGI NetAmp 0`, `Current_state`, `Robot_Feedback`, and `JointAngle`. Vision feature indices and command codes remain as in the source controller. The complete external vision/robot implementation and stream contract were not independently packaged or hardware-tested here. This is not a standalone clinical device distribution.

## Dependencies and reproducibility limits

The original hardware environment was not fully archived. Required imports include NumPy, SciPy, MNE, scikit-learn, pyRiemann, pyxdf, joblib, pylsl, pygame, keyboard, pytictoc, and matplotlib. No unverified historical version pins are invented. The offline decoder folder has a separately verified numerical environment. Installing that environment does not establish compatibility with old pickled operational models; use their matching creation environment or retrain from approved calibration inputs.

All changes in this folder are path/configuration and entry-point packaging changes, plus the documented metadata-path and empty-summary handling. The study-specific source paths and source/new-file hashes are kept in the private provenance record.
