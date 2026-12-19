# preprocess.py: filtering, ICA ocular-artifact removal, epoching and QC of the EEG recordings

import os
import re
import time
import pandas as pd
import numpy as np
from portable_config import CFG
import mne
import gc
import sys 
from glob import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from autoreject import get_rejection_threshold 
from eeg_utils import (
    load_xdf_raw
)

# ===================== CONFIG =====================
MAX_WORKERS = int(CFG.get('max_workers', 4))

BASE_DIR = CFG['base_dir']
DATA_DIR = os.path.join(BASE_DIR, "raw_data")

# --- Output folder (cleaned epochs and QC reports) ---
QC_CACHE_DIR = CFG['epochs_dir']
os.makedirs(QC_CACHE_DIR, exist_ok=True)
# -----------------------------

TRAIN_DIR = os.path.join(DATA_DIR, "Train")
REHAB_DIR = os.path.join(DATA_DIR, "4Rehab")

TARGET_SFREQ = 128 
EPOCH_TMIN, EPOCH_TMAX = -1.5, 2.5 
EOG_CHANNELS = ['E14', 'E17', 'E21'] 

USE_VIRTUAL_EOG = False 
ICA_EOG_TOP_K = 3       
ICA_EOG_FALLBACK_THRESH = 0.85 
ICA_EOG_MAX_PERCENT = 0.08 

UNIT_CORRECTION_STD_THRESHOLD_V = 1.0 
QC_THRESH_WARN_UV = 1000.0 

PATIENTS_TO_PROCESS = CFG['participant_order']

EPOCH_CLEAN_PTP_THRESHOLD_V = 100e-6 

# ==================================================
from mne import create_info
from mne.io import RawArray

def _pick_marker_stream(streams):
    name_candidates = {'Current_state','current_state','Markers','Marker','Events','event','Stim','stim'}
    type_candidates = {'Markers','Marker','Events','Stim'}
    for s in streams:
        try:
            nm = s['info']['name'][0]
            if nm in name_candidates: return s
        except Exception: pass
    for s in streams:
        try:
            tp = s['info']['type'][0]
            if tp in type_candidates: return s
        except Exception: pass
    return None

def load_xdf_raw(file_path):
    try:
        import pyxdf
        streams, _ = pyxdf.load_xdf(file_path, dejitter_timestamps=False)
    except Exception as e:
        print(f"[WARN] load_xdf failed: {e}"); return None, None

    eeg_stream = None
    eeg_name_candidates = {'EGI NetAmp 0','EEG','EEG_Stream','EEG-0'}
    for s in streams:
        nm = s['info'].get('name', [''])[0] if 'info' in s else ''
        if nm in eeg_name_candidates:
            eeg_stream = s; break
    if eeg_stream is None:
        print(f"[WARN] No EEG stream in {os.path.basename(file_path)} — skip"); return None, None

    marker_stream = _pick_marker_stream(streams)
    if marker_stream is None:
        print(f"[WARN] No marker stream in {os.path.basename(file_path)} — skip"); return None, None

    eeg = np.nan_to_num(np.array(eeg_stream['time_series']).T)
    eeg_ts = np.array(eeg_stream['time_stamps'])
    marker = np.array(marker_stream['time_series'])
    marker_ts = np.array(marker_stream['time_stamps'])
    srate = float(eeg_stream['info']['nominal_srate'][0])
    n_ch = eeg.shape[0]

    stim = np.zeros((1, eeg.shape[1]))
    ch_names = [f"E{i+1}" for i in range(n_ch)] + ["stim ch"]
    ch_types = ["eeg"] * n_ch + ["stim"]
    info = create_info(ch_names=ch_names, sfreq=srate, ch_types=ch_types)
    raw = RawArray(np.vstack([eeg, stim]), info, verbose=False)

    idx = np.round((marker_ts - eeg_ts[0]) * srate).astype(int)
    keep = (idx >= 0) & (idx < raw.n_times)
    if not np.any(keep):
        print(f"[WARN] All markers OOB after alignment — skip"); return None, None
    idx = idx[keep]
    if marker.ndim == 2:
        labs = marker[keep, 0].astype(int)
    else:
        labs = marker[keep].astype(int)
    events = np.c_[idx, np.zeros_like(idx), labs + 1]
    events = events[np.argsort(events[:,0])]
    raw.add_events(events, stim_channel='stim ch', replace=True)
    return raw, int(round(srate))

def _log(prefix, msg, start_time=None):
    """Print a timestamped log line."""
    elapsed = f" ({(time.time() - start_time):.1f}s)" if start_time else ""
    print(f"[{prefix}] {msg}{elapsed}")
    sys.stdout.flush() 

def log_data_scale(raw_obj, stage_name, log_prefix):
    """Log the mean standard deviation of the EEG channels in uV."""
    try:
        eeg_data = raw_obj.get_data(picks='eeg')
        if eeg_data.size > 0:
            data_std_dev_uv = np.mean(np.std(eeg_data, axis=1)) * 1e6 
            _log(log_prefix, f"Data scale ({stage_name}): mean std = {data_std_dev_uv:.2f} uV")
        else:
            _log(log_prefix, f"Data scale ({stage_name}): no EEG data.")
    except Exception as e:
        _log(log_prefix, f"[WARN] Data scale ({stage_name}) failed: {e}")

def get_file_pairs(train_dir, rehab_dir):
    """ 
    Pair calibration (Train) and rehabilitation (Rehab) recordings.
    """
    pairs = []
    _log("FileScan", f"Scanning Train folder: {train_dir}")
    _log("FileScan", f"Scanning Rehab folder: {rehab_dir}")
    
    train_files = glob(os.path.join(train_dir, "*.xdf"))
    rehab_files = glob(os.path.join(rehab_dir, "*.xdf"))

    if not train_files:
        _log("FileScan", "[WARN] No .xdf files in the Train folder.")
    if not rehab_files:
        _log("FileScan", "[WARN] No .xdf files in the 4Rehab folder.")

    train_map = {} # (pid, day) -> 'Train' file path
    
    for tf in train_files:
        match = re.search(r'(patient\d+)_(\d{6})', os.path.basename(tf))
        if match:
            pid, day = match.groups()
            train_map[(pid, day)] = tf
            
    for rf in rehab_files:
        match = re.search(r'(patient\d+)_(\d{6})', os.path.basename(rf))
        if match:
            pid, day = match.groups()
            key = (pid, day)
            if key in train_map:
                pairs.append({
                    'patient': pid,
                    'day': day,
                    'Train': train_map[key], 
                    'Rehab': rf
                })
    
    _log("FileScan", f"Found {len(pairs)} (Train, Rehab) file pairs.")
    return pairs

def run_ica(raw, eog_channels, use_virtual_eog, log_prefix):
    """
    Fit ICA, identify ocular (EOG) components and remove them.
    """
    t_start = time.time()
    _log(log_prefix, f"Fitting ICA (data high-pass filtered at 1 Hz)...")
    
    raw_ica = raw.copy() 
    
    ica = mne.preprocessing.ICA(n_components=0.99, max_iter='auto', random_state=97, method='fastica') 
    ica.fit(raw_ica, verbose=False) 
    n_components_total = ica.n_components_ 
    
    _log(log_prefix, f"Searching EOG components (use_virtual_eog={use_virtual_eog})...")
    eog_indices = []           
    eog_scores_raw = None      
    scores_for_pairing = None  
    detection_method = "N/A"
    is_event_based_success = False 

    if use_virtual_eog:
        _log(log_prefix, "[WARN] Virtual EOG not implemented; using EOG channels.")
        eog_channels_detect = eog_channels 
    else:
        eog_channels_detect = eog_channels

    # --- EOG component search ---
    try:
        # --- 1st: event-based ---
        _log(log_prefix, f"Searching EOG components (event-based)...")
        raw_eog_find = raw.copy()
        ch_types = {ch: 'eog' for ch in eog_channels_detect if ch in raw_eog_find.ch_names}
        raw_eog_find.set_channel_types(ch_types, verbose=False)
        eog_epochs = mne.preprocessing.create_eog_epochs(raw_eog_find, ch_name=eog_channels_detect, verbose=False)
        _log(log_prefix, f"{len(eog_epochs)} EOG events found.")

        if len(eog_epochs) > 5:
            eog_inds_found, eog_scores_found = ica.find_bads_eog(eog_epochs, threshold=2.5, verbose=False)
            if len(eog_inds_found) > 0:
                eog_indices = eog_inds_found
                eog_scores_raw = eog_scores_found 
                is_event_based_success = True 
                detection_method = "Event-based (Z-score)"
                _log(log_prefix, f"Event-based found {len(eog_inds_found)} candidates.")
            else:
                 _log(log_prefix, "Event-based found no candidates. Trying Correlation Fallback.")
                 detection_method = "Event-based Failed -> Correlation Fallback"
        else:
             _log(log_prefix, f"Low events (< 5). Trying Correlation Fallback.")
             detection_method = "Low Events -> Correlation Fallback"
        
        # --- 2nd: correlation-based (fallback) ---
        if not eog_indices: 
            eog_inds_found, eog_scores_found = ica.find_bads_eog(raw, ch_name=eog_channels_detect, measure='correlation', threshold=ICA_EOG_FALLBACK_THRESH, verbose=False)
            if len(eog_inds_found) > 0:
                eog_indices = eog_inds_found
                eog_scores_raw = eog_scores_found 
                is_event_based_success = False 
                _log(log_prefix, f"Correlation fallback found {len(eog_inds_found)} candidates.")
            else:
                _log(log_prefix, "Correlation fallback found no candidates. Skipping EOG removal.")
                detection_method = "All methods failed"

    except Exception as e:
        # --- 3rd: correlation retry if both failed ---
        _log(log_prefix, f"[WARN] Error during event-based search: {e}. Trying Correlation Fallback.")
        detection_method = "Event Error -> Correlation Fallback"
        try:
             eog_inds_found, eog_scores_found = ica.find_bads_eog(raw, ch_name=eog_channels_detect, measure='correlation', threshold=ICA_EOG_FALLBACK_THRESH, verbose=False)
             if len(eog_inds_found) > 0:
                 eog_indices = eog_inds_found
                 eog_scores_raw = eog_scores_found
                 is_event_based_success = False
                 _log(log_prefix, f"Correlation fallback found {len(eog_inds_found)} candidates.")
             else:
                 _log(log_prefix, "Correlation fallback found no candidates. Skipping EOG removal.")
                 detection_method = "All methods failed"
        except Exception as e2:
             _log(log_prefix, f"[FATAL] All EOG search methods failed: {e2}")
             detection_method = "All methods failed (Error)"

    # --- Final EOG component selection (top-K, over-rejection guard) ---
    final_eog_indices = []
    if eog_indices and eog_scores_raw is not None:
        eog_scores_np = np.asarray(eog_scores_raw) 
        scores_all_components = None
        sort_possible = False
        
        # --- One score per IC ---
        if eog_scores_np.ndim > 1: # 2D -> 1D
            if eog_scores_np.shape[1] == n_components_total: 
                scores_all_components = np.max(np.abs(eog_scores_np), axis=0)
                _log(log_prefix, f"Derived 1D scores ({scores_all_components.shape}) from 2D raw scores ({eog_scores_np.shape}).")
            else:
                 _log(log_prefix, f"[WARN] Unexpected 2D score shape ({eog_scores_np.shape}). Cannot derive 1D scores.")
                 detection_method += " (2D Score Shape Error)"
        elif eog_scores_np.ndim == 1:
            if len(eog_scores_np) == n_components_total: # scores for all ICs
                 scores_all_components = eog_scores_np
                 _log(log_prefix, f"Using 1D raw scores ({eog_scores_np.shape}) for all ICs.")
            elif len(eog_scores_np) == len(eog_indices): # scores for candidates only (event-based)
                 temp_scores = np.zeros(n_components_total) * np.nan 
                 try:
                      temp_scores[eog_indices] = eog_scores_np 
                      scores_all_components = temp_scores
                      _log(log_prefix, f"Expanded candidate scores ({eog_scores_np.shape}) to all ICs ({scores_all_components.shape}).")
                 except IndexError:
                      _log(log_prefix, f"[WARN] Indexing error expanding candidate scores. Skipping.")
                      detection_method += " (Score Expansion Error)"
            else: 
                 _log(log_prefix, f"[WARN] Unexpected 1D score length ({eog_scores_np.shape}). Skipping.")
                 detection_method += " (1D Score Length Error)"
        else: 
             _log(log_prefix, f"[WARN] Unexpected score dimension ({eog_scores_np.ndim}). Skipping.")
             detection_method += " (Score Dim Error)"

        # --- Scores of candidate components ---
        if scores_all_components is not None and len(scores_all_components) == n_components_total:
            try:
                scores_for_pairing = np.abs(scores_all_components[eog_indices]) 
                if len(eog_indices) == len(scores_for_pairing): # check extraction
                    sort_possible = True
                    _log(log_prefix, f"Successfully prepared {len(scores_for_pairing)} scores for {len(eog_indices)} candidates.")
                else: 
                    _log(log_prefix, f"[WARN] Length mismatch after extracting scores for candidates. Skipping sort/select.")
                    detection_method += " (Score Extract Mismatch)"
            except IndexError:
                _log(log_prefix, f"[WARN] Indexing error getting scores for candidates. Skipping sort/select.")
                detection_method += " (Score Index Error)"
        
        # --- Sort and select (when sort_possible) ---
        if sort_possible:
            sorted_idx_score_pairs = sorted(zip(eog_indices, scores_for_pairing), key=lambda item: item[1], reverse=True) 
            top_k_indices = [idx for idx, score in sorted_idx_score_pairs[:ICA_EOG_TOP_K]]
            _log(log_prefix, f"Top-{ICA_EOG_TOP_K} applied -> {len(top_k_indices)} candidates.")
            max_remove = int(np.ceil(n_components_total * ICA_EOG_MAX_PERCENT))
            _log(log_prefix, f"Over-rejection cap: {max_remove} (of {n_components_total} ICs, {ICA_EOG_MAX_PERCENT*100:.0f}%)")
            final_eog_indices = sorted(top_k_indices[:max_remove]) 
        else: 
             _log(log_prefix, f"Could not prepare scores for sorting. Skipping EOG removal.")
             # detection_method set above

    # --- Apply ICA ---
    if final_eog_indices:
        ica.exclude = final_eog_indices
        _log(log_prefix, f"Applying ICA (removing {len(final_eog_indices)} EOG components) [Method: {detection_method}]")
        ica.apply(raw, verbose=False) 
    else:
        _log(log_prefix, f"No EOG component identified; ICA not applied. [Method: {detection_method}]")
    
    _log(log_prefix, "ICA done.", t_start)
    return raw, ica, len(final_eog_indices) 

def smart_qc(epochs, pid, day, task_type, log_prefix):
    """
    Reject epochs with a global peak-to-peak threshold and return a QC report.
    """
    t_start = time.time()
    _log(log_prefix, f"[{len(epochs)} epochs] QC (global rejection) started...")
    
    try:
        event_id_map = {v: k for k, v in epochs.event_id.items()} 
        initial_events = [event_id_map.get(e, 'unknown') for e in epochs.events[:, 2]]
        initial_counts = pd.Series(initial_events).value_counts().to_dict()
    except Exception:
        initial_counts = {}
    
    n_initial = len(epochs)
    report = {
        'patient': pid,
        'day': day,
        'task_type': task_type,
        'n_initial': n_initial,
        'n_initial_grasp': initial_counts.get('grasp', 0),
        'n_initial_release': initial_counts.get('release', 0),
        'n_initial_rest': initial_counts.get('rest', 0),
    }

    picks_eeg = mne.pick_types(epochs.info, eeg=True, eog=False, stim=False)
    
    n_final = n_initial 
    epochs_clean = epochs 
    
    default_qc_results = {
        'n_final': n_initial, 'n_repaired': 0, 'n_dropped_local': 0, 'n_dropped_global': 0,
        'n_final_grasp': initial_counts.get('grasp', 0),
        'n_final_release': initial_counts.get('release', 0),
        'n_final_rest': initial_counts.get('rest', 0),
        'n_dropped_grasp': 0, 'n_dropped_release': 0, 'n_dropped_rest': 0,
        'mean_p2p_final_uv': np.nan, 'median_p2p_final_uv': np.nan,
        'min_p2p_final_uv': np.nan, 'max_p2p_final_uv': np.nan, 
        'thresh_global_uV': np.nan,
        'n_final_grasp_lt100uV': 0, 'n_final_release_lt100uV': 0, 'n_final_rest_lt100uV': 0 
    }

    if not picks_eeg.size:
        _log(log_prefix, "[WARN] No EEG channels; QC skipped.")
        report.update(default_qc_results)
        return epochs, report 

    # --- Global Rejection ---
    try:
        t_global_start = time.time()
        _log(log_prefix, "Estimating global threshold (get_rejection_threshold)...")
        thresh_global = get_rejection_threshold(epochs, 
                                                decim=1, 
                                                random_state=42)
        _log(log_prefix, "Global threshold estimated.", t_global_start)
        
        thresh_global_uv_val = thresh_global.get('eeg', np.inf) * 1e6
        if thresh_global_uv_val > QC_THRESH_WARN_UV:
             _log(log_prefix, f"[WARN] Global rejection threshold is unusually high ({thresh_global_uv_val:.1f} uV > {QC_THRESH_WARN_UV} uV).")
             
        _log(log_prefix, f"Applying global threshold ({thresh_global_uv_val:.1f} uV) (drop_bad)...")
        epochs.drop_bad(reject=thresh_global, verbose=False) 
        
        epochs_clean = epochs 
        n_final = len(epochs_clean)
        n_dropped_global = n_initial - n_final
        _log(log_prefix, f"Global rejection done: {n_dropped_global} epochs removed.")
        
        report['thresh_global_uV'] = thresh_global_uv_val 
        report['n_dropped_global'] = n_dropped_global
        
    except Exception as e_global_qc:
         _log(log_prefix, f"[ERROR] Global rejection failed: {e_global_qc}. QC skipped.")
         report.update(default_qc_results) 
         return epochs, report 
    # ---------------------------
    
    if n_final == 0: 
        _log(log_prefix, f"All epochs removed by global rejection (N={n_initial}). QC stopped.")
        report.update({
            'n_final': 0, 'n_repaired': 0, 'n_dropped_local': 0,
            'n_final_grasp': 0, 'n_final_release': 0, 'n_final_rest': 0,
            'n_dropped_grasp': initial_counts.get('grasp', 0),
            'n_dropped_release': initial_counts.get('release', 0),
            'n_dropped_rest': initial_counts.get('rest', 0),
            'mean_p2p_final_uv': np.nan, 'median_p2p_final_uv': np.nan,
            'min_p2p_final_uv': np.nan, 'max_p2p_final_uv': np.nan,
            'n_final_grasp_lt100uV': 0, 'n_final_release_lt100uV': 0, 'n_final_rest_lt100uV': 0 
        })
        return epochs_clean, report 

    report['n_repaired'] = 0
    report['n_dropped_local'] = 0
    report['n_final'] = n_final 

    # Final epoch counts per task
    try:
        final_events = epochs_clean.events[:, 2] 
        final_counts = pd.Series([event_id_map.get(e, 'unknown') for e in final_events]).value_counts().to_dict()
    except Exception as e_event_count:
        _log(log_prefix, f"[WARN] Final epoch count failed: {e_event_count}")
        final_counts = {}
        final_events = np.array([]) 

    # Peak-to-peak statistics of final epochs (min/max/mean/median)
    mean_p2p_final_uv = np.nan
    median_p2p_final_uv = np.nan
    min_p2p_final_uv = np.nan 
    max_p2p_final_uv = np.nan 
    n_final_grasp_lt100uV = 0
    n_final_release_lt100uV = 0
    n_final_rest_lt100uV = 0
    
    if n_final > 0:
        try:
            data_clean = epochs_clean.get_data(picks='eeg') 
            p2p_values_volt = np.ptp(data_clean, axis=-1) 
            max_p2p_per_epoch_volt = np.max(p2p_values_volt, axis=1) 
            
            mean_p2p_final_uv = np.mean(p2p_values_volt) * 1e6
            median_p2p_final_uv = np.median(p2p_values_volt) * 1e6
            min_p2p_final_uv = np.min(p2p_values_volt) * 1e6 
            max_p2p_final_uv = np.max(p2p_values_volt) * 1e6 
            
            # --- Epochs below 100 uV ---
            epochs_below_thresh_mask = max_p2p_per_epoch_volt < EPOCH_CLEAN_PTP_THRESHOLD_V 
            
            if len(final_events) == len(epochs_below_thresh_mask):
                events_below_thresh = final_events[epochs_below_thresh_mask] 
                
                n_final_grasp_lt100uV = int(np.sum(events_below_thresh == 1)) 
                n_final_release_lt100uV = int(np.sum(events_below_thresh == 2)) 
                n_final_rest_lt100uV = int(np.sum(events_below_thresh == 3)) 
                
                _log(log_prefix, f"Final epochs below 100 uV: Grasp={n_final_grasp_lt100uV}, Release={n_final_release_lt100uV}, Rest={n_final_rest_lt100uV}")
            else:
                 _log(log_prefix, "[WARN] Event and PTP counts differ; 100 uV count skipped.")
            # ------------------------------------------

        except Exception as e:
            _log(log_prefix, f"[WARN] PTP statistics failed: {e}")

    report.update({
        'n_final_grasp': final_counts.get('grasp', 0),
        'n_final_release': final_counts.get('release', 0),
        'n_final_rest': final_counts.get('rest', 0),
        'n_dropped_grasp': initial_counts.get('grasp', 0) - final_counts.get('grasp', 0),
        'n_dropped_release': initial_counts.get('release', 0) - final_counts.get('release', 0),
        'n_dropped_rest': initial_counts.get('rest', 0) - final_counts.get('rest', 0),
        'mean_p2p_final_uv': mean_p2p_final_uv,     
        'median_p2p_final_uv': median_p2p_final_uv,
        'min_p2p_final_uv': min_p2p_final_uv, 
        'max_p2p_final_uv': max_p2p_final_uv,
        'n_final_grasp_lt100uV': n_final_grasp_lt100uV,     
        'n_final_release_lt100uV': n_final_release_lt100uV, 
        'n_final_rest_lt100uV': n_final_rest_lt100uV        
    })
    
    _log(log_prefix, f"QC done (global drop:{n_dropped_global}, Final:{n_final})", t_start)
    return epochs_clean, report 

def save_qc_report(report_dict, qc_cache_dir):
    """
    Save the QC report as one CSV file per recording.
    """
    try:
        pid = report_dict['patient']
        day = report_dict['day']
        task_type = report_dict['task_type']
        
        filename = f"qc_summary_{pid}_{day}_{task_type}.csv"
        out_path = os.path.join(qc_cache_dir, filename)
        
        df_report = pd.DataFrame([report_dict])
        
        cols_order = [
            'patient', 'day', 'task_type', 
            'n_initial', 'n_initial_grasp', 'n_initial_release', 'n_initial_rest',
            'thresh_global_uV', 'n_dropped_global', 
            'n_final', 
            'n_final_grasp', 'n_final_release', 'n_final_rest',
            'n_dropped_grasp', 'n_dropped_release', 'n_dropped_rest',
            'min_p2p_final_uv', 'max_p2p_final_uv', 
            'mean_p2p_final_uv', 'median_p2p_final_uv',
            'n_final_grasp_lt100uV', 'n_final_release_lt100uV', 'n_final_rest_lt100uV' 
        ]
        valid_cols = [col for col in cols_order if col in df_report.columns]
        df_report = df_report[valid_cols] 
        
        df_report.to_csv(out_path, index=False, encoding='utf-8-sig', float_format='%.3f') 
        
    except Exception as e:
        _log("SaveQC", f"[ERROR] Saving QC report failed: {e}")


def process_and_save_epochs(pid, day, task_type, file_path, QC_CACHE_DIR, qc_cache_dir):
    """
    Load one XDF file, preprocess, run QC and save the cleaned epochs.
    """
    log_prefix = f"{pid}_{day}_{task_type}"
    t_start_total = time.time()

    # --- Output paths ---
    cache_path_epochs_fif = os.path.join(QC_CACHE_DIR, f"{log_prefix}-epo.fif") 
    
    # --- Skip if already processed ---
    if os.path.exists(cache_path_epochs_fif):
        _log(log_prefix, "Epochs file (.fif) already exists; skipped.")
        return log_prefix, "skipped_cache_exists"
    # -----------------------------

    raw = None
    epochs = None
    epochs_clean = None 

    try:
        # 1. Load XDF
        _log(log_prefix, "Loading...")
        raw, srate = load_xdf_raw(file_path)
        if raw is None:
            raise ValueError("XDF loading failed")
            
        # --- Unit check ---
        unit_scale_factor = 1.0 
        try:
            eeg_data = raw.get_data(picks='eeg')
            if eeg_data.size > 0: 
                 data_std_dev_v = np.mean(np.std(eeg_data, axis=1)) 
                 _log(log_prefix, f"Data scale (after loading): mean std = {data_std_dev_v * 1e6:.2f} uV ({data_std_dev_v:.2e} V)")
                 if data_std_dev_v > UNIT_CORRECTION_STD_THRESHOLD_V: 
                      unit_scale_factor = 1e-6 
                      _log(log_prefix, f"[WARN] Unusual amplitude; assuming uV stored as V, rescaling by {unit_scale_factor:.0e}.")
                      raw.apply_function(lambda x: x * unit_scale_factor, picks='eeg', verbose=False)
                      log_data_scale(raw, "after unit rescaling", log_prefix)
            else:
                 _log(log_prefix, "[WARN] Empty EEG data; unit check skipped.")
        except Exception as e_unit:
            _log(log_prefix, f"[WARN] Unit check failed: {e_unit}")
            
        # 2. MNE montage
        try:
            _log(log_prefix, "Setting MNE 'GSN-HydroCel-128' montage...")
            montage = mne.channels.make_standard_montage('GSN-HydroCel-128') 
            raw.set_montage(montage, on_missing='warn', verbose=False)
        except Exception as e:
            _log(log_prefix, f"[WARN] Montage failed: {e}. CAR may be inaccurate.")

        # 3. Notch (original sampling rate)
        _log(log_prefix, "Notch (60, 120 Hz)...")
        raw.notch_filter([60, 120], fir_design='firwin', verbose=False)
        
        # 4. Band-pass (original sampling rate)
        _log(log_prefix, "Band-pass (1-50 Hz)...")
        raw.filter(1.0, 50, fir_design='firwin', verbose=False) 
        log_data_scale(raw, "after filtering", log_prefix)

        # 5. Resampling
        if srate > TARGET_SFREQ:
             _log(log_prefix, f"Resampling ({srate} Hz -> {TARGET_SFREQ} Hz)...")
             t_resample_start = time.time()
             raw.resample(TARGET_SFREQ, npad='auto', verbose=False)
             srate = TARGET_SFREQ 
             _log(log_prefix, "Resampling done.", t_resample_start)

        # 6. CAR
        _log(log_prefix, "Common average reference...")
        raw.set_eeg_reference('average', projection=False, verbose=False)
        log_data_scale(raw, "after CAR", log_prefix)

        # 7. ICA
        raw, ica, n_ica_dropped = run_ica(raw, EOG_CHANNELS, USE_VIRTUAL_EOG, log_prefix)
        log_data_scale(raw, "after ICA", log_prefix)
        
        # 8. Epoching
        _log(log_prefix, f"Finding events (stim channel) and epoching (T:{EPOCH_TMIN}~{EPOCH_TMAX}s)...")
        events = mne.find_events(raw, stim_channel='stim ch', shortest_event=0, verbose=False)
        event_id_dict = {'grasp': 1, 'release': 2, 'rest': 3}
        if len(events) == 0:
            raise ValueError("mne.find_events found no events in 'stim ch'")
        epochs = mne.Epochs(raw, events, event_id=event_id_dict, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX, baseline=None, preload=True, verbose=False)
        if len(epochs) == 0:
            raise ValueError("Epoching failed (no events 1, 2, 3)")

        # 9. QC (global rejection, 100 uV count)
        epochs_clean, qc_report_dict = smart_qc(epochs, pid, day, task_type, log_prefix)
        # QC report
        save_qc_report(qc_report_dict, qc_cache_dir) 
        _log(log_prefix, f"QC report saved: {os.path.basename(qc_cache_dir)}/qc_summary_{pid}_{day}_{task_type}.csv")
        if len(epochs_clean) < 5: 
            raise ValueError(f"Too few epochs after QC (N={len(epochs_clean)})")

        # --- Save cleaned epochs ---
        t_save_epo_start = time.time()
        _log(log_prefix, f"Saving epochs -> {os.path.basename(cache_path_epochs_fif)}")
        epochs_clean.save(cache_path_epochs_fif, overwrite=True, verbose=False)
        _log(log_prefix, "Epochs saved.", t_save_epo_start)
        # ---------------------------------------------
        
        _log(log_prefix, f"Done.", t_start_total)
        return log_prefix, "success"

    except Exception as e:
        _log(log_prefix, f"[FATAL] Processing failed: {e}")
        # Remove a partially written epochs file
        if os.path.exists(cache_path_epochs_fif): 
            os.remove(cache_path_epochs_fif)
        return log_prefix, f"error: {e}"
        
    finally:
        # 11. Free memory
        try:
            del raw
            del epochs
            del epochs_clean 
            del raw_ica 
            del raw_eog_find 
            del eog_epochs 
            gc.collect()
        except Exception:
            pass 

def main():
    """
    Preprocess all file pairs and save the cleaned epochs.
    """
    print("="*50)
    print("EEG preprocessing: cleaned epochs")
    print(f"Data folder: {DATA_DIR}")
    print(f"Epochs folder: {QC_CACHE_DIR}")
    print(f"QC report folder: {QC_CACHE_DIR}")
    print(f"Parallel workers: {MAX_WORKERS}")
    print(f"Resampling: {TARGET_SFREQ} Hz")
    print(f"QC: global rejection")
    print(f"ICA EOG settings: TopK={ICA_EOG_TOP_K}, FallbackTh={ICA_EOG_FALLBACK_THRESH}, Max%={ICA_EOG_MAX_PERCENT*100:.0f}%")
    print(f"Participants: {PATIENTS_TO_PROCESS}")
    print("="*50)
    
    file_pairs = get_file_pairs(TRAIN_DIR, REHAB_DIR)
    
    if not file_pairs:
        print("[ERROR] No 'Train'/'Rehab' file pairs found.")
        return

    tasks = []
    skipped_pairs = 0 
    for pair in file_pairs:
        if pair['patient'] in PATIENTS_TO_PROCESS:
            tasks.append((pair['patient'], pair['day'], "Train", pair['Train'], QC_CACHE_DIR, QC_CACHE_DIR))
            tasks.append((pair['patient'], pair['day'], "4Rehab", pair['Rehab'], QC_CACHE_DIR, QC_CACHE_DIR))
        else:
             skipped_pairs += 1 
             
    if skipped_pairs > 0:
         print(f"[INFO] Skipped {skipped_pairs} file pairs of participants not listed.")

    if not tasks:
        print("[ERROR] No files to process for the listed participants.")
        return

    print(f"Processing {len(tasks)//2} pairs ({len(tasks)} files)...")
    
    results = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(process_and_save_epochs, pid, day, task_type, fpath, epochs_dir, qc_dir): (pid, day, task_type)
            for (pid, day, task_type, fpath, epochs_dir, qc_dir) in tasks
        }
        
        for i, future in enumerate(as_completed(future_to_task)):
            task_id = future_to_task[future] 
            log_prefix = f"{task_id[0]}_{task_id[1]}_{task_id[2]}"
            
            try:
                log_prefix_res, status = future.result()
                results[log_prefix_res] = status
                print(f"--- Done ({i+1}/{len(tasks)}) ---")
            except Exception as e:
                _log(log_prefix, f"[FATAL-POOL] Worker pool error: {e}")
                results[log_prefix] = f"error_pool: {e}"

    print("\n" + "="*50)
    print("All done. Summary:")
    print("="*50)
    
    status_counts = pd.Series(results.values()).value_counts()
    for status, count in status_counts.items():
        if 'error' in status.lower():
            print(f"  [error] {status}: {count}")
        elif 'skipped' in status:
            print(f"  [skipped] {status}: {count}")
        else:
            print(f"  [ok] {status}: {count}")
            
    print(f"\n[INFO] Cleaned epochs (*-epo.fif) saved in:")
    print(QC_CACHE_DIR)
    print("\n[INFO] QC reports (qc_summary_*.csv) saved in:")
    print(QC_CACHE_DIR)
    print("\n[NOTE] Global peak-to-peak rejection only.")
    print("="*50)

if __name__ == "__main__":
    main()