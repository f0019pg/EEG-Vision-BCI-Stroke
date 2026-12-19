# Online validation from controller logs

Manuscript Figure 5 and the online values in Results 3.2.

Input: the `*_rehab_data.npz` files written by `acquisition/Code04_BCI_RealTime_withRobot_usingModelTrainedWhole.py`, one per rehabilitation session. They hold the class predictions of the deployed decoders, not EEG. Files are not included.

```text
python analysis/online/online_validation.py LOG_FOLDER P001 P002 ...
```

| Quantity | Definition |
|---|---|
| Online recall | Windows in the cued grasp or release phase assigned to the target class |
| Online specificity | Rest-phase windows assigned to rest; whole rest phase and second half (late rest) |
| Assistance criterion | Five accumulated target-class predictions, as in the controller |
| Attempt versus rest | Criterion met within the first 15 decoder outputs of an attempt versus the last 15 outputs of the rest phase |
| Inference | Session values averaged within participant; exact sign-flip test across participants |

Notes

- Predictions were stored without timestamps. The comparison is matched on the number of decoder outputs, because both decoders ran at each step during rest.
- The rest cue asked participants to return the hand, so early rest can contain movement. Late rest was defined after inspecting the rest-phase time course.
- Rest-phase predictions were recorded only. The trigger was armed in the cued grasp and release phases.
- Requires NumPy and matplotlib. Output: printed summary and `Figure5_online_validation.png`.
