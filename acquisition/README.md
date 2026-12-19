# Acquisition and real-time control

Scripts used to run the sessions. They need the EEG amplifier, the vision module and the robotic glove, so they cannot be run from this repository alone.

| Script | Role |
|---|---|
| `Code01_CollectingData.py` | Auditory calibration sequence and LSL markers |
| `Code02_TrainModel_riemann_trainedWhole.py` | Trains grasp/rest and release/rest models on a calibration recording. 250 Hz, 1-s windows starting 0.6–2.4 s after the marker in 0.2-s steps |
| `Code04_BCI_RealTime_withRobot_usingModelTrainedWhole.py` | Real-time controller. 1-s window updated every 0.1 s, five accumulated target-class predictions for full assistance, 6-s timeout for grasp and release, 6-s rest |
| `preprocessing_pipeline.py` | Calibration preprocessing: window padding, band-pass, notch, crop |
| `rt_preprocessing_pipeline.py` | Real-time preprocessing and OAS covariance |

```text
python Code01_CollectingData.py --data-root DATA
python Code02_TrainModel_riemann_trainedWhole.py --data-root DATA --input-xdf calibration.xdf --session-label P001_S01
python Code04_BCI_RealTime_withRobot_usingModelTrainedWhole.py --data-root DATA --session-label P001_S01 --grasp-model grasp.pkl --release-model release.pkl --grasp-metadata grasp_meta.npz --release-metadata release_meta.npz
```

`--data-root` holds `audio`, `Model_trained`, `exp_parameter` and `result_realtime`. LSL stream names are `EGI NetAmp 0`, `Current_state`, `Robot_Feedback` and `JointAngle`.

Imports: NumPy, SciPy, MNE, scikit-learn, pyRiemann, pyxdf, joblib, pylsl, pygame, keyboard, pytictoc, matplotlib.
