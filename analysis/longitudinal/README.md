# Longitudinal EEG (Figures 7–9)

| Stage | Script | Input |
|---|---|---|
| EEG cleaning | `preprocessing/preprocess.py` | Calibration and rehabilitation XDF recordings |
| Per-session metrics | `preprocessing/save_metrics.py` | Cleaned epochs |
| Session list | `create_manifest.py` | Included-session CSV and metric files |
| Phase averages and cluster statistics | `analyze.py` | Manifest and metric files |
| Figures 7 and 8 | `../../visualization/longitudinal_figures.py` | Output of `analyze.py` |
| Figure 9 | same script with `--topography` | Output of `analyze.py` |

```sh
python analysis/longitudinal/preprocessing/preprocess.py --config config.json
python analysis/longitudinal/preprocessing/save_metrics.py --config config.json
python analysis/longitudinal/create_manifest.py --cache-dir metrics --approved-sessions approved_sessions.csv --output metrics_manifest.json
python analysis/longitudinal/analyze.py --manifest metrics_manifest.json --config config.json --output results/longitudinal
python visualization/longitudinal_figures.py --analysis-dir results/longitudinal --output results/figures
```

Copy `config.example.json` and fill in the participant order and lesion sides. Recordings are expected under `base_dir/raw_data/Train` and `base_dir/raw_data/4Rehab`.

Definitions

- Phases: sessions 1–5 early, 6–10 mid, 11–15 late. Sessions are averaged within participant and phase, and participants have equal weight.
- Power is task minus rest in dB, 0–2 s, 4–45 Hz.
- Figure 8: mid−early and late−early contrasts over 2 tasks × 2 hemispheres × 4 ROIs = 32 maps. One-sample t, clusters with four-neighbour adjacency, all 64 sign assignments, maximum cluster mass across the 32 maps.
- Figure 9 bands: 8–10, 10–12, 12–20 and 20–30 Hz, inclusive.

Requires NumPy, SciPy, pandas, Matplotlib and MNE. The preprocessing scripts also import pyxdf, scikit-learn, pyRiemann, antropy and autoreject.
