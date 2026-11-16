"""Rebuild participant-level phase summaries and exact Figure 7 inference.

Starts from reviewed, rest-normalized metrics NPZ files, not raw EEG. Session
inclusion and phase labels are inherited from the supplied reviewed manifest
and caches. No new baseline correction, smoothing, or lesion reassignment.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import platform

import numpy as np
import pandas as pd
import scipy
from scipy import ndimage, stats

PHASES = ['Early', 'Mid', 'Late']
TASKS = ['Grasp', 'Release']
HEMISPHERES = ['Ipsilesional', 'Contralesional']
CACHE_HEMISPHERES = ['Impaired', 'Intact']
ROIS = ['Frontal', 'Central', 'Parietal', 'Occipital']
BANDS = ['LowALpha', 'HighAlpha', 'LowBeta', 'HighBeta']
BAND_LIMITS_HZ = [[8, 10], [10, 12], [12, 20], [20, 30]]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_phase_means(manifest_path, config):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    participants = config['participant_order']
    if len(participants) != len(set(participants)):
        raise ValueError('participant_order contains duplicate identifiers')
    if len(manifest) != config['expected_sessions']:
        raise ValueError('Manifest size differs from expected_sessions')
    groups, records, seen = {}, [], set()
    freqs = times = channel_names = None
    for item in manifest:
        path = Path(item['path'])
        if not path.is_absolute():
            path = manifest_path.parent / path
        path = path.resolve()
        if path in seen:
            raise ValueError(f'Duplicate manifest input: {path.name}')
        seen.add(path)
        actual_hash = sha256(path)
        if actual_hash != item['sha256']:
            raise ValueError(f'Input hash mismatch: {path.name}')
        with np.load(path, allow_pickle=False) as data:
            participant, phase = str(data['patient']), str(data['phase'])
            if participant not in participants or phase not in PHASES:
                raise ValueError(f'Unexpected participant/phase: {path.name}')
            f, t = data['TFR_freqs'], data['TFR_times']
            channels = data['TopoTS_ch_names'].tolist()
            if freqs is None:
                freqs, times, channel_names = f.copy(), t.copy(), channels
            if not np.array_equal(freqs, f) or not np.array_equal(times, t):
                raise ValueError('All cache frequency/time grids must match')
            if channels != channel_names or not np.array_equal(data['TopoTS_times'], t):
                raise ValueError('Topography metadata differ across caches')
            tm = (t >= 0) & (t <= 2)
            ersp = np.array([[[data[f'ERSP_{roi}-{hem}_{task}'][:, tm]
                              for roi in ROIS] for hem in CACHE_HEMISPHERES]
                            for task in TASKS], dtype=float)
            # Producer stores band-mean task-minus-rest dB already. Applying
            # another log/baseline transform would change the scientific values.
            top = np.array([[data[f'TopoTS_{band}_data_{task}'][:, tm].mean(1)
                             for band in BANDS] for task in TASKS], dtype=float)
            if not np.isfinite(ersp).all() or not np.isfinite(top).all():
                raise ValueError(f'Non-finite cached values: {path.name}')
            groups.setdefault((participant, phase), []).append((path.name, ersp, top))
            records.append(dict(participant=participant, phase=phase,
                                filename=path.name, sha256=actual_hash,
                                cache_session_index=int(data['session_index'])))
    for participant in participants:
        for phase in PHASES:
            if (participant, phase) not in groups:
                raise ValueError(f'Missing participant/phase: {participant}/{phase}')
            groups[participant, phase].sort(key=lambda item: item[0])
    means = np.array([[np.mean([x[1] for x in groups[p, ph]], axis=0)
                       for ph in PHASES] for p in participants])
    topography = np.array([[np.mean([x[2] for x in groups[p, ph]], axis=0)
                            for ph in PHASES] for p in participants])
    return means, topography, freqs, times[(times >= 0) & (times <= 2)], channel_names, records


def clusters(values, threshold):
    """Original t statistic, signed clusters, four-neighbour adjacency."""
    sd = values.std(0, ddof=1)
    tt = np.divide(values.mean(0), sd / np.sqrt(len(values)),
                   out=np.zeros_like(sd), where=sd > 1e-14)
    found = []
    for direction in (1, -1):
        labels, count = ndimage.label(direction * tt > threshold)
        for label in range(1, count + 1):
            mask = labels == label
            found.append((float(np.abs(tt[mask]).sum()), mask, direction))
    return found


def exact_clusters(maps, times, freqs):
    n = maps.shape[0]
    # This release implements the manuscript's six-participant exact analysis.
    if n != 6:
        raise ValueError('The reviewed manuscript pipeline requires six participants')
    metadata = [(task, hem, roi, phase + '−Early')
                for task in TASKS for hem in HEMISPHERES for roi in ROIS
                for phase in PHASES[1:]]
    differences = np.array([maps[:, pi, ti, hi, ri] - maps[:, 0, ti, hi, ri]
                            for ti in range(2) for hi in range(2)
                            for ri in range(4) for pi in (1, 2)])
    threshold = stats.t.ppf(.975, n - 1)
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    observed = [clusters(values, threshold) for values in differences]
    null = np.zeros((len(signs), len(differences)))
    for si, signs_i in enumerate(signs):
        for mi, values in enumerate(differences):
            null[si, mi] = max((c[0] for c in clusters(
                values * signs_i[:, None, None], threshold)), default=0)
    global_null = null.max(1)
    rows, within_masks, global_masks = [], [], []
    for mi, items in enumerate(observed):
        within = np.zeros(differences.shape[-2:], dtype=bool)
        across = within.copy()
        for ci, (mass, mask, direction) in enumerate(items):
            pw = float(np.mean(null[:, mi] >= mass - 1e-9))
            pg = float(np.mean(global_null >= mass - 1e-9))
            if pw < .05:
                within |= mask
            if pg < .05:
                across |= mask
            fi, tt = np.where(mask)
            rows.append(dict(zip(['task', 'hemisphere', 'roi', 'contrast'], metadata[mi]),
                             cluster=ci + 1, p_within_map=pw, p_across_32_maps=pg,
                             mass=mass, sign=direction, pixels=int(mask.sum()),
                             time_min=float(times[tt.min()]), time_max=float(times[tt.max()]),
                             freq_min=float(freqs[fi.min()]), freq_max=float(freqs[fi.max()])))
        within_masks.append(within)
        global_masks.append(across)
    return pd.DataFrame(rows), np.array(within_masks), np.array(global_masks), null


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True,
                        help='Reviewed JSON list of {path,sha256}; paths relative to manifest or absolute')
    parser.add_argument('--config', type=Path, required=True,
                        help='JSON containing participant_order and expected_sessions')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    means, topo, freqs, times, channels, records = load_phase_means(args.manifest, config)
    np.savez_compressed(out / 'participant_phase_means.npz', ersp=means, topography=topo,
                        times=times, freqs=freqs, participants=config['participant_order'],
                        phases=PHASES, tasks=TASKS, hemispheres=HEMISPHERES, rois=ROIS,
                        ch_names=channels, bands=BANDS, band_limits_hz=BAND_LIMITS_HZ)
    sessions = pd.DataFrame(records)
    sessions.to_csv(out / 'included_sessions.csv', index=False)
    sessions.groupby(['participant', 'phase']).size().unstack().reindex(
        index=config['participant_order'], columns=PHASES).to_csv(out / 'session_counts.csv')
    rows, within, across, null = exact_clusters(means, times, freqs)
    rows.to_csv(out / 'figure7_exact_clusters.csv', index=False)
    np.savez_compressed(out / 'figure7_inference.npz', within_map=within,
                        across_32_maps=across, null_maxima=null, times=times, freqs=freqs)
    summary = dict(sessions=len(records), participants=len(means),
                   within_map_significant_clusters=int((rows.p_within_map < .05).sum()),
                   across_32_maps_significant_clusters=int((rows.p_across_32_maps < .05).sum()),
                   minimum_global_p=float(rows.p_across_32_maps.min()), permutations=64,
                   maps=32, time_window_s=[0, 2], inferential_smoothing=False,
                   aggregation='all included sessions within participant and cached phase, then equal participant weights',
                   raw_preprocessing_rerun=False, phase_source='cache labels unchanged',
                   topography_status='0–2s all-session alternative; not asserted identical to historical Figure 8',
                   versions=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__, pandas=pd.__version__))
    (out / 'analysis_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
