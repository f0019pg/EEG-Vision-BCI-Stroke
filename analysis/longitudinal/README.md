# Longitudinal EEG and Figures 6–8

This directory separates retained upstream producers from the verified participant-level reanalysis. No recordings, participant identifiers, clinical records, cached arrays, or manuscript photographs are included in the public package. The sample identifiers in `config.example.json` are placeholders.

## What can be reproduced

| Stage | Entry point | Input | Validation in this release |
|---|---|---|---|
| Raw EEG cleaning | `upstream/preprocess.py` | Paired calibration and rehabilitation XDF recordings | Retained functions/classes match the original source AST; full raw cohort was **not rerun** |
| Per-session metrics | `upstream/save_metrics.py` | Reviewed cleaned `*-epo.fif` files | Retained functions/classes match the original v15 producer; full metrics production was **not rerun** |
| Reviewed input selection | `create_manifest.py` | Explicit approved-session CSV and metrics NPZ files | Manifest hashing/selection exercised on the reviewed session set |
| Phase summaries and Figure 7 inference | `analyze.py` | Reviewed manifest and metrics NPZ files | 88 files reread and hash checked; all phase ERSP/topography arrays exactly match saved reference; 1,061 cluster results match; independent exact-null implementation agrees |
| Figures 6 and 7 | `../../visualization/longitudinal_figures.py` | Recomputed arrays and cluster masks | PNG/PDF/SVG generated; same numerical data and matched hemisphere spans; portable layout is not a pixel-identical PowerPoint export |
| Figure 8 alternative | Same renderer, `--figure8-alternative` | Recomputed channel-level phase arrays | All-session 0–2 s topography; deliberately labelled **alternative**, not a verified reproduction of the historical Figure 8 raster |

The primary exact analysis has four clusters below .05 within their individual maps, but none below .05 after the joint maximum-cluster correction across 32 maps (minimum corrected p = .09375). This is a regression check for the reviewed dataset, not a fixed answer hard-coded into the implementation.

## Environment

The cache-level analysis was executed with Python 3.14.6, NumPy 2.5.1, SciPy 1.18.0, pandas 3.0.5, Matplotlib 3.11.1, and MNE 1.12.1. These record the validation environment, not proof of the environment used when the historical raw caches were produced.

Core dependencies: `numpy scipy pandas matplotlib`. Figure 8 additionally needs `mne`. Upstream sources additionally import `pyxdf scikit-learn pyriemann antropy autoreject` and their dependencies. The retained utility contains decoder helpers not called by longitudinal cleaning, but its module imports still require their packages. No platform-specific runtime or user-specific Python executable is embedded in the public scripts.

## Run each stage explicitly

Run these commands from the public package root with an environment containing the dependencies. Copy the example config to a **private working location** and supply the actual participant order and reviewed lesion-side metadata. Config paths resolve relative to that config file, not the shell working directory. Use fresh output folders when rerunning historical producers.

```sh
python analysis/longitudinal/upstream/preprocess.py --config /path/to/private/config.json
python analysis/longitudinal/upstream/save_metrics.py --config /path/to/private/config.json
python analysis/longitudinal/create_manifest.py --cache-dir /path/to/reviewed/metrics --approved-sessions /path/to/approved_sessions.csv --output /path/to/private/metrics_manifest.json
python analysis/longitudinal/analyze.py --manifest /path/to/private/metrics_manifest.json --config /path/to/private/config.json --output /path/to/local_results/longitudinal
python visualization/longitudinal_figures.py --analysis-dir /path/to/local_results/longitudinal --output /path/to/local_results/figures
```

The sample config requires `base_dir/raw_data/Train` and `base_dir/raw_data/4Rehab`. The historical reader expects filenames containing `patient<number>_<YYMMDD>` and pairs sessions with both recordings. This naming convention is inherited, not a claim that arbitrary XDF stream formats are supported. Clean outputs retain `patient<number>_<YYMMDD>_Train-epo.fif` / `_4Rehab-epo.fif` names. The raw cleaner handles stream/event selection, filtering, common-average reference, ICA and QC according to the preserved functions. Review logs and QC before accepting its outputs.

The approved-session CSV must contain `session` and `Longitudinal_EEG`, with explicit `True/False` or `1/0` values. The manifest builder selects **calibration (`Train`) metrics only**. It does not decide which sessions should be excluded. `analyze.py` refuses a hash mismatch, duplicate inputs, wrong session count, missing participant-phase cells, incompatible grids, or non-finite arrays.

## Scientific definitions and boundaries

- Sessions are averaged within each participant and **cached phase**. Participant phase means receive equal weight. The reanalysis does not silently regroup dates or move phase boundaries.
- Historical metric production indexes the available cleaned dates to assign Early 1–5, Mid 6–10, and Late ≥11. Changes in upstream inclusion can change those assignments. A regenerated cohort therefore requires session/phase reconciliation before replacing reviewed caches.
- ROI ERSP values are already task-minus-rest dB. The reanalysis crops to 0–2 s, adds no baseline correction, and applies no inferential smoothing.
- Figure 7 compares Mid−Early and Late−Early across 2 tasks × 2 hemispheres × 4 ROIs × 2 contrasts = 32 maps. Six paired participants produce 64 exact synchronized sign assignments. Positive/negative clusters are separated; four-neighbour adjacency and absolute t-mass are retained. The maximum over all 32 maps supplies the analysis-wide correction. This procedure assumes joint sign symmetry.
- The source v15 bands are 8–10, 10–12, 12–20 and 20–30 Hz with inclusive endpoints, so adjacent bands share their boundary bin. Channel topographies already contain band-mean task-minus-rest dB; do not log or baseline them again. Figure 8 is descriptive, with no additional significance test in this renderer.
- The manuscript's historical Figure 8 artwork has separate raster/layout provenance. Its exact producing run is not established by reproducing the newer all-session arrays. Do not replace it with the alternative without checking the intended aggregation, time window, band definitions and caption.
- Figure 9 is a separate feature export. Its historical session-band window is 0–1.5 s. The [correlations adapter](../correlations/README.md) can read this module's full ERSP phase arrays and restrict them to that interval before band averaging. It must not use the precomputed 0–2 s topography summaries. This connected route reproduced the same participant ranks and exact correlations; floating-point reduction order changed feature values by at most 0.000000352 dB.

## Manual/design figures

Figure 1 combines system photography and a designed architecture diagram; Figure 2 is a study-flow/schedule diagram based on author-supplied counts; Figure 3 contains retained task illustrations with redesigned labels. They are not EEG analysis outputs. Regenerating their numerical analysis cannot recreate photographs, artwork, consent records or study allocation facts. Source assets and editable layout files need separate review and licensing/consent checks before public release.
