# -*- coding: utf-8 -*-
"""
save_metrics.py: per-session task-minus-rest time-frequency power (ERSP), PSD and
topography summaries from the cleaned epochs written by preprocess.py.
"""
import os, re, time, sys, gc
import numpy as np
from portable_config import CFG
import mne
import antropy as ant
from glob import glob
from collections import defaultdict

# ===================== CONFIG =====================
BASE_DIR = CFG['base_dir']
CACHE_DIR = CFG['epochs_dir']
METRICS_CACHE_DIR = CFG['metrics_dir']
os.makedirs(METRICS_CACHE_DIR, exist_ok=True)

PATIENTS_TO_PROCESS = CFG['participant_order']
RIGHT_HEM_IMPAIRED_PIDS = CFG['right_hemisphere_impaired']
PHASE_MAP = {'Early': list(range(1,6)), 'Mid': list(range(6,11)), 'Late': list(range(11,16))}
PHASES = ['Early','Mid','Late']
CONDITIONS = ['Offline','Online']

# ROI channel groups (HydroCel-128 names)
ROI_CHANNELS = {
    'Frontal':   {'Left':['E23','E19','E20','E28','E27','E24'], 'Right':['E4','E3','E123','E117','E118','E124']},
    'Central':   {'Left':['E35','E29','E30','E42','E41','E36'], 'Right':['E111','E110','E103','E93','E105','E104']},
    'Parietal':  {'Left':['E47','E53','E60','E59','E51','E52'], 'Right':['E86','E98','E97','E91','E85','E92']},
    'Occipital': {'Left':['E65','E66','E71','E74','E69','E70'], 'Right':['E84','E90','E89','E82','E76','E83']},
}

# ---- ERD/TFR/PSD settings ----
ERD_ROI = 'Central'
TFR_FREQS = np.arange(4, 46, 1)
TFR_N_CYCLES = np.where(TFR_FREQS <= 12, 6, 7)
TFR_TIME_BW = 4.0      # DPSS time-bandwidth
TFR_DECIM = 1          # no decimation

PSD_METHOD = 'welch'
PSD_FMIN, PSD_FMAX = 8, 30
PSD_N_FFT = 512
PSD_N_OVERLAP = int(PSD_N_FFT * 0.5)
TOPO_FREQ_RANGE = (8, 30)

# ---- Frequency bands (topographies) ----
BANDS = {
    "LowALpha": (8, 10), "HighAlpha": (10, 12),
    "LowBeta": (12, 20),
    "HighBeta": (20, 30),
}
# ---- Mu suppression window ----
MU_FREQ_RANGE = (8, 12)
MU_TIME_RANGE = (0.0, 1.5)
MU_ROIS = ['Central']

CALC_N_JOBS = int(CFG.get('calculation_jobs', 4))
# ===================== Entropy (task x ROI x band) =====================
# Saved keys:
#   SampEn_<Task>_<ROI>-<Hemi>_<Band>
#   PermEn_<Task>_<ROI>-<Hemi>_<Band>
# e.g. SampEn_Grasp_Central-Impaired_Mu

# Bands
ENT_BANDS= BANDS
# Entropy parameters
ENT_SAMPEN_M       = 2
ENT_SAMPEN_R_RATIO = 0.2     # r = 0.2 * signal_std
ENT_PERMEN_ORDER   = 3
ENT_PERMEN_DELAY   = 1

def _bandpass_copy(epochs, f1, f2):
    """Band-pass a copy of the epochs; None if epochs is None or empty."""
    if epochs is None or len(epochs) == 0:
        return None
    return epochs.copy().filter(f1, f2, fir_design='firwin', n_jobs=1, verbose=False)

def _sampen_vec(X, m=ENT_SAMPEN_M, r=None):
    """Mean sample entropy across trials."""
    import numpy as np, antropy as ant
    X = [np.asarray(v).ravel() for v in X]
    vals=[]
    for v in X:
        s = np.std(v)
        if s < 1e-12: vals.append(np.nan); continue
        try:
            vals.append(ant.sample_entropy(v, order=m, tolerance=(r if r is not None else ENT_SAMPEN_R_RATIO*s)))
        except Exception:
            vals.append(np.nan)
    vals = np.asarray(vals, float)
    return float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float('nan')

def _permen_vec(X, order=ENT_PERMEN_ORDER, delay=ENT_PERMEN_DELAY):
    """Mean normalized permutation entropy across trials."""
    import numpy as np, antropy as ant
    X = [np.asarray(v).ravel() for v in X]
    vals=[]
    for v in X:
        s = np.std(v)
        if s < 1e-12: vals.append(np.nan); continue
        try:
            vals.append(ant.perm_entropy(v, order=order, delay=delay, normalize=True))
        except Exception:
            vals.append(np.nan)
    vals = np.asarray(vals, float)
    return float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float('nan')

def _epochs_to_roi_arrays(epochs, roi_ch_names):
    """
    Channel-averaged time series of each trial for the selected channels.
    Returns: list of 1D arrays, length n_trials.
    """
    import numpy as np
    if epochs is None or len(epochs)==0: return []
    picks = [i for i, ch in enumerate(epochs.ch_names) if ch in roi_ch_names]
    if not picks: return []
    # data: (n_epochs, n_channels, n_times)
    data = epochs.get_data()[:, picks, :]
    trial_mean = np.nanmean(data, axis=1)  # (n_epochs, n_times), channel mean per trial
    return [trial_mean[i] for i in range(trial_mean.shape[0])]

def compute_entropy_for_tasks_and_bands(ep_grasp, ep_release, ep_rest, roi_channels, condition_tag):
    """
    SampEn/PermEn per task x ROI x band, saved as task minus rest.
      - ep_grasp/release/rest: mne.Epochs or None
      - roi_channels: ROI_CHANNELS dict (ROI -> {'Left': [], 'Right': []})
      - condition_tag: 'Offline' or 'Online' (not used in keys)
    Returns: dict
    """
    import numpy as np
    out = {}

    TASKS = []
    if ep_grasp   is not None and len(ep_grasp)>0:   TASKS.append(("Grasp",   ep_grasp))
    if ep_release is not None and len(ep_release)>0: TASKS.append(("Release", ep_release))
    if ep_rest    is None   or  len(ep_rest)==0:     return out  # rest required

    # per band: band-pass, ROI trial series, SampEn/PermEn
    for band_name, (f1,f2) in ENT_BANDS.items():
        ep_rest_b = _bandpass_copy(ep_rest, f1, f2)
        # four ROIs
        for roi in ("Frontal", "Central", "Parietal", "Occipital"):
            for side, hemi_label in (("Left","Impaired"), ("Right","Intact")):
                chs = roi_channels.get(roi, {}).get(side, [])
                rest_trials = _epochs_to_roi_arrays(ep_rest_b, chs) if chs else []
                if len(rest_trials)==0:
                    rest_sampen = rest_permen = np.nan
                else:
                    rest_sampen = _sampen_vec(rest_trials)
                    rest_permen = _permen_vec(rest_trials)

                # each task
                for task_name, ep_task in TASKS:
                    ep_task_b = _bandpass_copy(ep_task, f1, f2)
                    task_trials = _epochs_to_roi_arrays(ep_task_b, chs) if chs else []
                    if len(task_trials)==0:
                        sampen_task = permen_task = np.nan
                    else:
                        sampen_task = _sampen_vec(task_trials)
                        permen_task = _permen_vec(task_trials)

                    # task minus rest (scalar)
                    out[f"SampEn_{task_name}_{roi}-{hemi_label}_{band_name}"] = float(sampen_task - rest_sampen) if np.all(np.isfinite([sampen_task, rest_sampen])) else float('nan')
                    out[f"PermEn_{task_name}_{roi}-{hemi_label}_{band_name}"] = float(permen_task - rest_permen)   if np.all(np.isfinite([permen_task, rest_permen])) else float('nan')

    return out
# ===============================================================================

def _log(prefix, msg, start_time=None):
    elapsed = f" ({(time.time()-start_time):.1f}s)" if start_time else ""
    print(f"[{prefix}] {msg}{elapsed}"); sys.stdout.flush()

def get_patient_sessions(cache_dir, patients_to_include):
    files = glob(os.path.join(cache_dir, "patient*_*-epo.fif"))
    sessions = defaultdict(list)
    for f in files:
        m = re.search(r'(patient\d+)_(\d{6})', os.path.basename(f))
        if m:
            pid, day = m.groups()
            if pid in patients_to_include:
                sessions[pid].append(day)
    # one entry per recording date
    for pid in sessions:
        sessions[pid] = sorted(list(set(sessions[pid])))
    return sessions

def map_day_to_phase(day_list, phase_map):
    day_phase, session_indices = {}, {}
    for i, day in enumerate(day_list):
        idx = i+1; session_indices[day]=idx
        ph=None
        for ph_name, idxs in phase_map.items():
            if idx in idxs: ph=ph_name; break
        if ph is None and idx >= phase_map.get('Late',[np.inf])[0]: ph='Late'
        day_phase[day] = ph if ph else 'Unknown'
    return day_phase, session_indices

def get_channel_mapping_for_flip(ch_names,
                                 tol_midline=5e-3,
                                 tol_mirror=1.5e-2,
                                 prefer_manual=True):
    """
    Left-right channel swap map for GSN-HydroCel-128.
    - midline channels (|x| < tol_midline) map to themselves
    - the nearest mirror position (-x, y, z) must lie within tol_mirror
    - a swap requires A->B and B->A; otherwise the channel maps to itself
    - two sources with the same target are both cancelled (bijection)
    """
    try:
        mont = mne.channels.make_standard_montage('GSN-HydroCel-128')
        pos = mont.get_positions()['ch_pos']
    except Exception as e:
        print(f"[ERROR] montage load failed: {e}")
        return None

    # fixed pairs
    manual_pairs = {
        'E35':'E111','E29':'E110','E30':'E103','E42':'E93','E41':'E105','E36':'E104',
        'E47':'E86', 'E53':'E98', 'E60':'E97', 'E59':'E91','E51':'E85', 'E52':'E92',
        'E23':'E4',  'E19':'E3',  'E20':'E123','E28':'E117','E27':'E118','E24':'E124',
    }
    manual_pairs.update({v:k for k,v in list(manual_pairs.items())})

    used = [c for c in ch_names if c in pos]
    if not used:
        print("[WARN] no overlap between ch_names and montage ch_pos")
        return None
    coords = {c: np.array(pos[c]) for c in used}

    # automatic candidates: nearest mirror position within tolerance
    auto_partner = {}
    for a in used:
        xa,ya,za = coords[a]
        if abs(xa) < tol_midline:
            auto_partner[a] = a  # midline
            continue
        mirror = np.array([-xa, ya, za])
        d_best, b_best = 1e9, None
        for b in used:
            if b == a: 
                continue
            d = np.linalg.norm(coords[b] - mirror)
            if d < d_best:
                d_best, b_best = d, b
        if d_best <= tol_mirror:
            auto_partner[a] = b_best
        else:
            auto_partner[a] = a  # ambiguous: no swap

    # require a mutual match
    for a in list(auto_partner.keys()):
        b = auto_partner[a]
        if a == b:
            continue
        if auto_partner.get(b, b) != a:
            auto_partner[a] = a  # not mutual: cancel

    # final map: fixed pairs first, then automatic
    mapping = {}
    used_set = set(used)
    for a in used:
        if prefer_manual and (a in manual_pairs) and (manual_pairs[a] in used_set):
            mapping[a] = manual_pairs[a]
        else:
            mapping[a] = auto_partner[a]

    # enforce a bijection: cancel duplicated targets
    target2src = {}
    for a,b in list(mapping.items()):
        if a == b:
            continue
        if b in target2src and target2src[b] != a:
            # duplicated target: cancel both
            prev = target2src[b]
            mapping[a] = a
            mapping[prev] = prev
        else:
            target2src[b] = a

    # log
    n_swap = sum(1 for a,b in mapping.items() if a != b)
    print(f"[FlipMap] total={len(mapping)}, swapped={n_swap}, self={len(mapping)-n_swap}")
    return mapping

def flip_data_channels_mne(epochs, log_prefix):
    _log(log_prefix, "Right-hemisphere lesion: mirroring channels...")
    epochs = epochs.copy()
    mapping = get_channel_mapping_for_flip(epochs.ch_names)
    if mapping is None:
        _log(log_prefix, "[ERROR] Channel mapping failed; skipped.")
        return epochs

    # 1) temporary names to avoid collisions
    tmp_map = {}
    for src, dst in mapping.items():
        if src == dst:  # e.g. midline
            continue
        tmp_map[src] = f"{src}__TMP__"
    try:
        if tmp_map:
            epochs.rename_channels(tmp_map)
    except Exception as e:
        _log(log_prefix, f"[ERROR] Temporary rename failed: {e}")
        return epochs

    # 2) final names
    final_map = {}
    for src, dst in mapping.items():
        if src == dst:
            continue
        final_map[f"{src}__TMP__"] = dst
    try:
        if final_map:
            epochs.rename_channels(final_map)
        # reorder
        new_names = sorted(epochs.ch_names)
        epochs.reorder_channels(new_names)
    except Exception as e:
        _log(log_prefix, f"[ERROR] Final rename failed: {e}")
        return epochs

    return epochs

def compute_psd(epochs, fmin, fmax, n_fft, n_overlap, n_jobs, log_prefix):
    picks_eeg = mne.pick_types(epochs.info, eeg=True)
    if len(picks_eeg)==0: _log(log_prefix,"[ERROR] No EEG channels."); return None,None,None
    try:
        spec = epochs.compute_psd(method=PSD_METHOD, fmin=fmin,fmax=fmax,
                                  n_fft=n_fft, n_overlap=n_overlap,n_jobs=n_jobs,
                                  average='mean', picks='eeg', verbose=False)
        psd, freqs = spec.get_data(return_freqs=True)
        chn = spec.ch_names
        if psd.ndim==3: psd = np.nanmean(psd, axis=0)  # (n_ch,n_freq)
        return psd, freqs, chn
    except Exception as e:
        _log(log_prefix, f"[ERROR] PSD failed: {e}")
        return None,None,None

def compute_tfr(epochs, freqs, n_cycles, n_jobs):
    try:
        tfr = epochs.compute_tfr(
        method='multitaper',
        freqs=freqs, n_cycles=n_cycles,
        time_bandwidth=TFR_TIME_BW,
        use_fft=True, return_itc=False, average=True,
        decim=TFR_DECIM, output='power', picks='eeg',
        n_jobs=n_jobs, verbose=False
    )
        return tfr
    except Exception as e:
        _log("ComputeTFR", f"[ERROR] TFR failed: {e}"); return None

def ensure_reorder_like(current_epochs, example_info, log_prefix):
    if current_epochs.ch_names != example_info['ch_names']:
        try:
            current_epochs.reorder_channels(example_info['ch_names'])
        except Exception as e_reorder:
            try:
                common = list(set(current_epochs.ch_names) & set(example_info['ch_names']))
                current_epochs.pick([ch for ch in example_info['ch_names'] if ch in common])
            except Exception as e_pick:
                _log(log_prefix, f"[ERROR] Channel reordering failed: {e_reorder}/{e_pick}")
                return None
    if len(current_epochs.ch_names) != len(example_info['ch_names']):
        _log(log_prefix, f"[ERROR] Channel count mismatch ({len(current_epochs.ch_names)} vs {len(example_info['ch_names'])})")
        return None
    return current_epochs


def main():
    _log("Main","Started")
    _log("Main", f"Input: {CACHE_DIR}")
    _log("Main", f"Output: {METRICS_CACHE_DIR}")

    patient_sessions = get_patient_sessions(CACHE_DIR, PATIENTS_TO_PROCESS)
    if not patient_sessions:
        print("[ERROR] No epochs files found."); return

    # reference channel info
    example_info=None
    try:
        first_pid = PATIENTS_TO_PROCESS[0]; first_day = patient_sessions[first_pid][0]
        pth = os.path.join(CACHE_DIR, f"{first_pid}_{first_day}_Train-epo.fif")
        if not os.path.exists(pth): pth = os.path.join(CACHE_DIR, f"{first_pid}_{first_day}_4Rehab-epo.fif")
        _log("Main", f"Reference info: {os.path.basename(pth)}")
        ex = mne.read_epochs(pth, preload=False, verbose=False); example_info=ex.info.copy(); del ex
        if first_pid in RIGHT_HEM_IMPAIRED_PIDS:
            flip_map = get_channel_mapping_for_flip(example_info['ch_names'])
            if flip_map:
                example_info.rename_channels(flip_map)
                sorted_names = sorted(example_info.ch_names)
                example_info = mne.pick_info(example_info, mne.pick_channels(example_info.ch_names, include=sorted_names, ordered=True))
    except Exception as e:
        _log("Main", f"[FATAL] Reference info failed: {e}"); return

    n_processed=n_skipped=0
    for pid, days in patient_sessions.items():
        _log("Main", f"Participant {pid} ({len(days)} sessions)")
        needs_flip = pid in RIGHT_HEM_IMPAIRED_PIDS
        day_phase_map, session_idx_map = map_day_to_phase(days, PHASE_MAP)

        for day in days:
            phase = day_phase_map.get(day,'Unknown'); sess_idx = session_idx_map.get(day,-1)
            if phase=='Unknown': continue

            for task_flag in ["Train","4Rehab"]:
                cond = 'Offline' if task_flag=='Train' else 'Online'
                tag = f"{pid}_{day}_{task_flag}"
                npz_path = os.path.join(METRICS_CACHE_DIR, f"{tag}-metrics.npz")

                if os.path.exists(npz_path):
                    _log(tag, "NPZ exists; skipped")
                    n_skipped+=1; continue

                epo_path = os.path.join(CACHE_DIR, f"{tag}-epo.fif")
                if not os.path.exists(epo_path):
                    _log(tag, "No epo.fif; skipped"); continue

                try:
                    epochs = mne.read_epochs(epo_path, preload=True, verbose=False)
                    if needs_flip: epochs = flip_data_channels_mne(epochs, tag)
                    epochs = ensure_reorder_like(epochs, example_info, tag)
                    if epochs is None: continue

                    # split by event
                    ep_rest   = epochs['rest']    if 'rest' in epochs.event_id else None
                    ep_grasp  = epochs['grasp']   if 'grasp' in epochs.event_id else None
                    ep_release= epochs['release'] if 'release' in epochs.event_id else None
                    if ep_rest is None or len(ep_rest)==0: _log(tag,"[WARN] No rest epochs; skipped"); continue
                    if (ep_grasp is None or len(ep_grasp)==0) and (ep_release is None or len(ep_release)==0):
                        _log(tag,"[WARN] No task epochs; skipped"); continue

                    # session metadata
                    out = dict(patient=pid, day=day, task_type_flag=task_flag, condition=cond,
                               phase=phase, session_index=sess_idx)

                    # PSD (all task epochs)
                    task_list = []
                    if ep_grasp is not None and len(ep_grasp)>0: task_list.append(ep_grasp)
                    if ep_release is not None and len(ep_release)>0: task_list.append(ep_release)
                    ep_all = mne.concatenate_epochs(task_list) if task_list else None

                    psd_rest, f_psd, ch_psd = compute_psd(ep_rest, PSD_FMIN,PSD_FMAX,PSD_N_FFT,PSD_N_OVERLAP,CALC_N_JOBS, tag)
                    psd_all, _, _ = compute_psd(ep_all, PSD_FMIN,PSD_FMAX,PSD_N_FFT,PSD_N_OVERLAP,CALC_N_JOBS, tag)
                    if psd_rest is not None and psd_all is not None and psd_rest.shape==psd_all.shape:
                        mask = (f_psd>=TOPO_FREQ_RANGE[0]) & (f_psd<=TOPO_FREQ_RANGE[1])
                        topo_diff = (psd_all[:,mask]-psd_rest[:,mask]).mean(axis=1)  # [n_ch]
                        out['TopomapDiff_data'] = topo_diff.astype('float32')
                        out['TopomapDiff_ch_names'] = np.array(ch_psd)

                    # ---- Rest TFR (once per session) ----
                    tfr_r_cached = compute_tfr(ep_rest, TFR_FREQS, TFR_N_CYCLES, CALC_N_JOBS)
                    if tfr_r_cached is None:
                        _log(tag, "[WARN] TFR (rest) failed"); continue

                    # ---- TFR and derived metrics per task (Grasp/Release/AllTask) ----
                    TASKS = []
                    if ep_grasp  is not None and len(ep_grasp)>0:  TASKS.append(("Grasp", ep_grasp))
                    if ep_release is not None and len(ep_release)>0: TASKS.append(("Release", ep_release))
                    if ep_all    is not None and len(ep_all)>0:      TASKS.append(("AllTask", ep_all))

                    # TFR metadata
                    tfr_meta_written = False

                    for task_name, ep_task in TASKS:
                        tfr_r = tfr_r_cached                               # reuse
                        tfr_t = compute_tfr(ep_task, TFR_FREQS, TFR_N_CYCLES, CALC_N_JOBS)
                        if tfr_t is None: _log(tag, f"[WARN] TFR (task) failed ({task_name})"); continue
                        if tfr_t.data.shape != tfr_r.data.shape or tfr_t.ch_names != tfr_r.ch_names:
                            _log(tag, f"[WARN] TFR shape mismatch({task_name})"); continue

                        eps=1e-20
                        # ---- ERSPsrc: log-power ----
                        logp_task = np.log10(tfr_t.data + eps)  # [n_ch, n_freq, n_time]
                        logp_rest = np.log10(tfr_r.data + eps)  # [n_ch, n_freq, n_time]

                        # ---- diff dB: Task dB − Rest dB ----
                        diff_db = 10*np.log10(tfr_t.data+eps) - 10*np.log10(tfr_r.data+eps)  # [n_ch,n_freq,n_time]
                        ch_names_tfr = tfr_t.ch_names
                        freqs = tfr_t.freqs.astype('float32'); times = tfr_t.times.astype('float32')

                        # metadata (once)
                        if not tfr_meta_written:
                            out['TFR_freqs'] = freqs
                            out['TFR_times'] = times
                            out['ch_names'] = np.array(ch_names_tfr)
                            tfr_meta_written = True

                        # --- ERSP (ROI x hemisphere) and ERSPsrc ---
                        for roi in ROI_CHANNELS.keys():
                            for side, hemi_label in [('Left','Impaired'), ('Right','Intact')]:
                                roi_key = f"{roi}-{hemi_label}"
                                chans = ROI_CHANNELS[roi][side]
                                picks = [i for i,ch in enumerate(ch_names_tfr) if ch in chans]
                                if not picks: continue

                                # ERSP: Task dB − Rest dB
                                roi_mat = np.nanmean(diff_db[picks, ...], axis=0)  # [n_freq,n_time]
                                out[f"ERSP_{roi_key}_{task_name}"] = roi_mat.astype('float32')

                                # ERSPsrc: ROI-mean log-power (task/rest), float16
                                roi_task_src = np.nanmean(logp_task[picks, ...], axis=0).astype('float32')
                                roi_rest_src = np.nanmean(logp_rest[picks, ...], axis=0).astype('float32')
                                out[f"ERSPsrc_{roi_key}_{task_name}"] = roi_task_src
                                rest_key = f"ERSPsrc_{roi_key}_Rest"
                                if rest_key not in out:
                                    out[rest_key] = roi_rest_src

                        # --- ERD time course (Central-Left: impaired, Central-Right: intact) ---
                        def _erd_timeseries(roi_text):
                            region, side = roi_text.split('-')
                            chans = ROI_CHANNELS[region][side]
                            picks = [i for i,ch in enumerate(ch_names_tfr) if ch in chans]
                            if not picks: return None
                            return np.nanmean(diff_db[picks, ...], axis=0)  # [n_freq,n_time]
                        erd_imp = _erd_timeseries(f"{ERD_ROI}-Left")
                        erd_int = _erd_timeseries(f"{ERD_ROI}-Right")
                        if erd_imp is not None: out[f"ERD_Impaired_{task_name}"] = erd_imp.astype('float32')
                        if erd_int is not None: out[f"ERD_Intact_{task_name}"]   = erd_int.astype('float32')

                        # --- Mu suppression (central/parietal ROI) ---
                        for roi in MU_ROIS:
                            for side, hemi_label in [('Left','Impaired'), ('Right','Intact')]:
                                chans = ROI_CHANNELS[roi][side]
                                picks = [i for i,ch in enumerate(ch_names_tfr) if ch in chans]
                                if not picks: continue
                                roi_mat = np.nanmean(diff_db[picks, ...], axis=0)  # [n_freq,n_time]
                                fmask = (freqs>=MU_FREQ_RANGE[0]) & (freqs<=MU_FREQ_RANGE[1])
                                tmask = (times>=MU_TIME_RANGE[0]) & (times<=MU_TIME_RANGE[1])
                                if np.any(fmask) and np.any(tmask):
                                    out[f"MuSupp_{roi}-{hemi_label}_{task_name}"] = float(np.nanmean(roi_mat[fmask][:, tmask]))
                            # --- Entropy: task x ROI x band ---
                                entropy_dict = compute_entropy_for_tasks_and_bands(
                                    ep_grasp, ep_release, ep_rest, ROI_CHANNELS, tag  # tag='Offline'/'Online'
                                )
                                out.update(entropy_dict)


                        # --- TopoTS (channel x time per band) ---
                        for bname, (f1,f2) in BANDS.items():
                            fmask = (freqs>=f1) & (freqs<=f2)
                            if not np.any(fmask): continue
                            ch_time = np.nanmean(diff_db[:, fmask, :], axis=1).astype('float32')  # [n_ch, n_time]
                            out[f"TopoTS_{bname}_data_{task_name}"] = ch_time
                        out["TopoTS_times"] = times
                        out["TopoTS_ch_names"] = np.array(ch_names_tfr)

                    # save
                    if out:
                        np.savez_compressed(npz_path, **out)
                        _log(tag, f"Metrics saved -> {os.path.basename(npz_path)}")
                        n_processed += 1
                except Exception as e:
                    _log(tag, f"[ERROR] Session failed: {e}"); continue

        gc.collect()

    print("\n"+"="*60)
    print("All metrics computed")
    print(f"Saved: {n_processed} / skipped: {n_skipped}")
    print("Output folder:", METRICS_CACHE_DIR)
    print("="*60)

if __name__ == "__main__":
    main()
