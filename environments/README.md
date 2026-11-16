# Analysis environments

The revised manuscript analyses were run in more than one environment. Do not treat the historical acquisition environment and the reanalysis environment as interchangeable.

| Stage | Recorded environment |
|---|---|
| Calibration benchmark / recorded rehabilitation EEG | Python 3.14.6; MNE 1.12.1; pyRiemann 0.12; scikit-learn 1.9.1; SciPy 1.18.0; benchmark also PyTorch 2.14.1 |
| Clinical tests and neural–clinical correlations | Python 3.14.6; NumPy 2.5.1; SciPy 1.18.0 |
| Longitudinal EEG reanalysis | Python 3.12.14; NumPy 2.4.4; SciPy 1.18.0 |
| Experimental acquisition | Historical machine environment; a complete lockfile was not recovered |

These are recorded versions, not a claim that every possible OS/Python combination was tested. Package-specific requirements live alongside the relevant analyses. Create a separate virtual environment for each Python version. Do not replace a working laboratory acquisition environment with these analysis dependencies.

During packaging, tests may use the currently available Python 3.14.6 environment. Such tests are identified in VALIDATION.md. Exact reruns should retain the recorded versions, random seeds and hardware settings. GPU training may vary across platforms even when the seed is fixed.
