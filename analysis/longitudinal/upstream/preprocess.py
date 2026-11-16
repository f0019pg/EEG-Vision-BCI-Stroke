# 파일 이름: save_clean_epochs.py
# (process_and_save_cache.py 와 같은 폴더 또는 원하는 위치에 저장하세요)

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
from Linux_util_ver1_ import (
    load_xdf_raw
)

# ===================== CONFIG =====================
MAX_WORKERS = int(CFG.get('max_workers', 4))

BASE_DIR = CFG['base_dir']
DATA_DIR = os.path.join(BASE_DIR, "raw_data")

# --- [수정] 저장 폴더 분리 ---
# QC 리포트 저장 위치 (기존 TFR 캐시 폴더와 동일하게 유지)
QC_CACHE_DIR = CFG['epochs_dir']
# 전처리된 Epochs 데이터(*-epo.fif) 저장 위치 (새 폴더)
os.makedirs(QC_CACHE_DIR, exist_ok=True)
# -----------------------------

TRAIN_DIR = os.path.join(DATA_DIR, "Train")
REHAB_DIR = os.path.join(DATA_DIR, "4Rehab")

TARGET_SFREQ = 128 
# TFR 관련 설정 제거됨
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
    """ 로그 출력 함수 """
    elapsed = f" ({(time.time() - start_time):.1f}s)" if start_time else ""
    print(f"[{prefix}] {msg}{elapsed}")
    sys.stdout.flush() 

def log_data_scale(raw_obj, stage_name, log_prefix):
    """주어진 Raw 객체의 EEG 채널 평균 표준편차를 uV 단위로 로깅"""
    try:
        eeg_data = raw_obj.get_data(picks='eeg')
        if eeg_data.size > 0:
            data_std_dev_uv = np.mean(np.std(eeg_data, axis=1)) * 1e6 
            _log(log_prefix, f"데이터 스케일 ({stage_name}): 평균 std = {data_std_dev_uv:.2f} uV") 
        else:
            _log(log_prefix, f"데이터 스케일 ({stage_name}): EEG 데이터 없음.") 
    except Exception as e:
        _log(log_prefix, f"[WARN] 데이터 스케일 ({stage_name}) 계산 중 오류: {e}") 

def get_file_pairs(train_dir, rehab_dir):
    """ 
    명시된 Train/Rehab 디렉토리에서 파일을 찾아 쌍을 맞춥니다.
    """
    pairs = []
    _log("FileScan", f"Train 폴더 탐색: {train_dir}")
    _log("FileScan", f"Rehab 폴더 탐색: {rehab_dir}")
    
    train_files = glob(os.path.join(train_dir, "*.xdf"))
    rehab_files = glob(os.path.join(rehab_dir, "*.xdf"))

    if not train_files:
        _log("FileScan", "[WARN] Train 폴더에서 .xdf 파일을 찾을 수 없습니다.")
    if not rehab_files:
        _log("FileScan", "[WARN] 4Rehab 폴더에서 .xdf 파일을 찾을 수 없습니다.")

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
    
    _log("FileScan", f"총 {len(pairs)}개의 (Train, Rehab) 파일 쌍을 찾았습니다.")
    return pairs

def run_ica(raw, eog_channels, use_virtual_eog, log_prefix):
    """
    ICA를 학습하고 EOG 컴포넌트를 탐색하여 제거합니다.
    (v21 로직과 동일)
    """
    t_start = time.time()
    _log(log_prefix, f"ICA 학습 시작 (데이터는 이미 1Hz HPF 가정)...")
    
    raw_ica = raw.copy() 
    
    ica = mne.preprocessing.ICA(n_components=0.99, max_iter='auto', random_state=97, method='fastica') 
    ica.fit(raw_ica, verbose=False) 
    n_components_total = ica.n_components_ 
    
    _log(log_prefix, f"EOG 컴포넌트 탐색 (use_virtual_eog={use_virtual_eog})...")
    eog_indices = []           
    eog_scores_raw = None      
    scores_for_pairing = None  
    detection_method = "N/A"
    is_event_based_success = False 

    if use_virtual_eog:
        _log(log_prefix, "[WARN] Virtual EOG 로직 미구현. 실제 EOG 채널 사용.")
        eog_channels_detect = eog_channels 
    else:
        eog_channels_detect = eog_channels

    # --- EOG 탐색 시도 ---
    try:
        # --- 1순위: 이벤트 기반 ---
        _log(log_prefix, f"EOG 컴포넌트 탐색 (1순위: 이벤트 기반) 중...")
        raw_eog_find = raw.copy()
        ch_types = {ch: 'eog' for ch in eog_channels_detect if ch in raw_eog_find.ch_names}
        raw_eog_find.set_channel_types(ch_types, verbose=False)
        eog_epochs = mne.preprocessing.create_eog_epochs(raw_eog_find, ch_name=eog_channels_detect, verbose=False)
        _log(log_prefix, f"EOG 이벤트 {len(eog_epochs)}개 탐색됨.")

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
        
        # --- 2순위: 상관관계 기반 (Fallback) ---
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
        # --- 3순위: 완전 실패 시 상관관계 재시도 ---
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

    # --- 최종 EOG 컴포넌트 선정 (Top-K 및 Over-rejection Guard) ---
    final_eog_indices = []
    if eog_indices and eog_scores_raw is not None:
        eog_scores_np = np.asarray(eog_scores_raw) 
        scores_all_components = None
        sort_possible = False
        
        # --- 모든 IC에 대한 1D 대표 점수 배열 생성 ---
        if eog_scores_np.ndim > 1: # 2D -> 1D
            if eog_scores_np.shape[1] == n_components_total: 
                scores_all_components = np.max(np.abs(eog_scores_np), axis=0)
                _log(log_prefix, f"Derived 1D scores ({scores_all_components.shape}) from 2D raw scores ({eog_scores_np.shape}).")
            else:
                 _log(log_prefix, f"[WARN] Unexpected 2D score shape ({eog_scores_np.shape}). Cannot derive 1D scores.")
                 detection_method += " (2D Score Shape Error)"
        elif eog_scores_np.ndim == 1:
            if len(eog_scores_np) == n_components_total: # 이미 전체 IC 점수
                 scores_all_components = eog_scores_np
                 _log(log_prefix, f"Using 1D raw scores ({eog_scores_np.shape}) for all ICs.")
            elif len(eog_scores_np) == len(eog_indices): # 이벤트 기반 결과처럼 후보 점수만 있는 경우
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

        # --- 후보 인덱스에 해당하는 점수 추출 ---
        if scores_all_components is not None and len(scores_all_components) == n_components_total:
            try:
                scores_for_pairing = np.abs(scores_all_components[eog_indices]) 
                if len(eog_indices) == len(scores_for_pairing): # 추출 성공 확인
                    sort_possible = True
                    _log(log_prefix, f"Successfully prepared {len(scores_for_pairing)} scores for {len(eog_indices)} candidates.")
                else: 
                    _log(log_prefix, f"[WARN] Length mismatch after extracting scores for candidates. Skipping sort/select.")
                    detection_method += " (Score Extract Mismatch)"
            except IndexError:
                _log(log_prefix, f"[WARN] Indexing error getting scores for candidates. Skipping sort/select.")
                detection_method += " (Score Index Error)"
        
        # --- 정렬 및 선택 (sort_possible = True 인 경우) ---
        if sort_possible:
            sorted_idx_score_pairs = sorted(zip(eog_indices, scores_for_pairing), key=lambda item: item[1], reverse=True) 
            top_k_indices = [idx for idx, score in sorted_idx_score_pairs[:ICA_EOG_TOP_K]]
            _log(log_prefix, f"Top-{ICA_EOG_TOP_K} applied -> {len(top_k_indices)} candidates.")
            max_remove = int(np.ceil(n_components_total * ICA_EOG_MAX_PERCENT))
            _log(log_prefix, f"Over-rejection cap: {max_remove} (of {n_components_total} ICs, {ICA_EOG_MAX_PERCENT*100:.0f}%)")
            final_eog_indices = sorted(top_k_indices[:max_remove]) 
        else: 
             _log(log_prefix, f"Could not prepare scores for sorting. Skipping EOG removal.")
             # detection_method 는 위에서 이미 변경됨

    # --- ICA 적용 ---
    if final_eog_indices:
        ica.exclude = final_eog_indices
        _log(log_prefix, f"ICA 적용 (최종 EOG {len(final_eog_indices)}개 컴포넌트 제거) [Method: {detection_method}]")
        ica.apply(raw, verbose=False) 
    else:
        _log(log_prefix, f"제거할 EOG 컴포넌트를 최종적으로 찾지 못했습니다. ICA 적용 안 함. [Method: {detection_method}]")
    
    _log(log_prefix, "ICA 완료.", t_start)
    return raw, ica, len(final_eog_indices) 

def smart_qc(epochs, pid, day, task_type, log_prefix):
    """
    Global Rejection Threshold를 사용하여 Epoch을 QC하고 상세 리포트를 반환합니다.
    (v33 로직과 동일)
    """
    t_start = time.time()
    _log(log_prefix, f"[{len(epochs)}개 에포크] 스마트 QC (Global Rejection Only) 시작...")
    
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
        _log(log_prefix, "[WARN] EEG 채널이 없습니다. QC 스킵.")
        report.update(default_qc_results)
        return epochs, report 

    # --- Global Rejection ---
    try:
        t_global_start = time.time()
        _log(log_prefix, "Global Threshold 계산 시작 (get_rejection_threshold)...")
        thresh_global = get_rejection_threshold(epochs, 
                                                decim=1, 
                                                random_state=42)
        _log(log_prefix, "Global Threshold 계산 완료.", t_global_start)
        
        thresh_global_uv_val = thresh_global.get('eeg', np.inf) * 1e6
        if thresh_global_uv_val > QC_THRESH_WARN_UV:
             _log(log_prefix, f"[WARN] Global rejection threshold가 비정상적으로 높습니다 ({thresh_global_uv_val:.1f} uV > {QC_THRESH_WARN_UV} uV).")
             
        _log(log_prefix, f"Global Threshold ({thresh_global_uv_val:.1f} uV) 적용 (drop_bad)...")
        epochs.drop_bad(reject=thresh_global, verbose=False) 
        
        epochs_clean = epochs 
        n_final = len(epochs_clean)
        n_dropped_global = n_initial - n_final
        _log(log_prefix, f"Global Rejection 완료: {n_dropped_global}개 에포크 제거됨.")
        
        report['thresh_global_uV'] = thresh_global_uv_val 
        report['n_dropped_global'] = n_dropped_global
        
    except Exception as e_global_qc:
         _log(log_prefix, f"[ERROR] Global Rejection 중 오류 발생: {e_global_qc}. QC 스킵.")
         report.update(default_qc_results) 
         return epochs, report 
    # ---------------------------
    
    if n_final == 0: 
        _log(log_prefix, f"Global Drop으로 모든 Epoch이 제거됨 (N={n_initial}). QC 중단.")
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

    # 최종 에포크 개수 계산 (Task별)
    try:
        final_events = epochs_clean.events[:, 2] 
        final_counts = pd.Series([event_id_map.get(e, 'unknown') for e in final_events]).value_counts().to_dict()
    except Exception as e_event_count:
        _log(log_prefix, f"[WARN] 최종 에포크 이벤트 개수 계산 실패: {e_event_count}")
        final_counts = {}
        final_events = np.array([]) 

    # 최종 에포크 PTP 통계 (Min/Max/Mean/Median) 계산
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
            
            # --- 100uV 이하 에포크 개수 계산 ---
            epochs_below_thresh_mask = max_p2p_per_epoch_volt < EPOCH_CLEAN_PTP_THRESHOLD_V 
            
            if len(final_events) == len(epochs_below_thresh_mask):
                events_below_thresh = final_events[epochs_below_thresh_mask] 
                
                n_final_grasp_lt100uV = int(np.sum(events_below_thresh == 1)) 
                n_final_release_lt100uV = int(np.sum(events_below_thresh == 2)) 
                n_final_rest_lt100uV = int(np.sum(events_below_thresh == 3)) 
                
                _log(log_prefix, f"최종 에포크 중 100uV 미만: Grasp={n_final_grasp_lt100uV}, Release={n_final_release_lt100uV}, Rest={n_final_rest_lt100uV}")
            else:
                 _log(log_prefix, "[WARN] 이벤트 개수와 PTP 값 개수가 불일치하여 100uV 이하 개수 계산 불가.")
            # ------------------------------------------

        except Exception as e:
            _log(log_prefix, f"[WARN] 최종 에포크 PTP 계산 실패: {e}")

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
    
    _log(log_prefix, f"스마트 QC 완료 (Global Drop:{n_dropped_global}, Final:{n_final})", t_start)
    return epochs_clean, report 

def save_qc_report(report_dict, qc_cache_dir): # [수정] 입력 인자 이름 변경
    """
    QC 결과를 *개별 CSV 파일*로 QC_CACHE_DIR에 저장합니다.
    """
    try:
        pid = report_dict['patient']
        day = report_dict['day']
        task_type = report_dict['task_type']
        
        filename = f"qc_summary_{pid}_{day}_{task_type}.csv"
        out_path = os.path.join(qc_cache_dir, filename) # QC 저장 경로 사용
        
        df_report = pd.DataFrame([report_dict])
        
        cols_order = [
            'patient', 'day', 'task_type', 
            'n_initial', 'n_initial_grasp', 'n_initial_release', 'n_initial_rest',
            'thresh_global_uV', 'n_dropped_global', 
            # 'n_dropped_local', 'n_repaired', # v30 제거됨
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
        _log("SaveQC", f"[ERROR] QC 리포트 저장 실패: {e}")

# [수정] TFR 계산 함수 제거됨

# [수정] v34: process_one_file 함수 이름 변경 및 로직 수정
def process_and_save_epochs(pid, day, task_type, file_path, QC_CACHE_DIR, qc_cache_dir):
    """
    XDF 파일 하나를 로드, 전처리, QC 후 최종 Epochs 객체를 저장하는 단일 작업
    (v34) TFR 계산 제거, Epochs 저장 추가
    """
    log_prefix = f"{pid}_{day}_{task_type}"
    t_start_total = time.time()

    # --- 캐시 파일 경로 정의 ---
    cache_path_epochs_fif = os.path.join(QC_CACHE_DIR, f"{log_prefix}-epo.fif") 
    
    # --- 캐시 존재 여부 확인 ---
    if os.path.exists(cache_path_epochs_fif):
        _log(log_prefix, "이미 Epochs 캐시 파일(.fif)이 존재하여 건너<0xEB><0x9A><0xA9>니다.")
        return log_prefix, "skipped_cache_exists"
    # -----------------------------

    raw = None
    epochs = None
    epochs_clean = None 

    try:
        # 1. XDF 로드
        _log(log_prefix, "로드 시작...")
        raw, srate = load_xdf_raw(file_path)
        if raw is None:
            raise ValueError("XDF 로드 실패")
            
        # --- 단위 확인 및 교정 ---
        unit_scale_factor = 1.0 
        try:
            eeg_data = raw.get_data(picks='eeg')
            if eeg_data.size > 0: 
                 data_std_dev_v = np.mean(np.std(eeg_data, axis=1)) 
                 _log(log_prefix, f"데이터 스케일 (로드 직후): 평균 std = {data_std_dev_v * 1e6:.2f} uV ({data_std_dev_v:.2e} V)")
                 if data_std_dev_v > UNIT_CORRECTION_STD_THRESHOLD_V: 
                      unit_scale_factor = 1e-6 
                      _log(log_prefix, f"[WARN] 데이터 진폭 비정상적. uV->V 오류 가정, {unit_scale_factor:.0e}배 스케일 조정 적용.")
                      raw.apply_function(lambda x: x * unit_scale_factor, picks='eeg', verbose=False)
                      log_data_scale(raw, "단위 교정 후", log_prefix)
            else:
                 _log(log_prefix, "[WARN] EEG 데이터 비어있어 단위 확인/교정 스킵.")
        except Exception as e_unit:
            _log(log_prefix, f"[WARN] 데이터 단위 확인/교정 중 오류: {e_unit}")
            
        # 2. MNE 몽타주 설정
        try:
            _log(log_prefix, "MNE 'GSN-HydroCel-128' 몽타주 설정 중...")
            montage = mne.channels.make_standard_montage('GSN-HydroCel-128') 
            raw.set_montage(montage, on_missing='warn', verbose=False)
        except Exception as e:
            _log(log_prefix, f"[WARN] 몽타주 설정 실패: {e}. CAR이 부정확할 수 있습니다.")

        # 3. Notch (원본 srate)
        _log(log_prefix, "Notch (60, 120Hz) 적용 중...")
        raw.notch_filter([60, 120], fir_design='firwin', verbose=False)
        
        # 4. Band-pass (원본 srate)
        _log(log_prefix, "Band-pass (1.0-50Hz) 적용 중...")
        raw.filter(1.0, 50, fir_design='firwin', verbose=False) 
        log_data_scale(raw, "필터 적용 후", log_prefix) 

        # 5. 다운샘플링
        if srate > TARGET_SFREQ:
             _log(log_prefix, f"다운샘플링 중... ({srate}Hz -> {TARGET_SFREQ}Hz)")
             t_resample_start = time.time()
             raw.resample(TARGET_SFREQ, npad='auto', verbose=False)
             srate = TARGET_SFREQ 
             _log(log_prefix, "다운샘플링 완료.", t_resample_start)

        # 6. CAR
        _log(log_prefix, "CAR (Common Average Reference) 적용 중...")
        raw.set_eeg_reference('average', projection=False, verbose=False)
        log_data_scale(raw, "CAR 적용 후", log_prefix) 

        # 7. ICA
        raw, ica, n_ica_dropped = run_ica(raw, EOG_CHANNELS, USE_VIRTUAL_EOG, log_prefix)
        log_data_scale(raw, "ICA 적용 후", log_prefix) 
        
        # 8. Epoching
        _log(log_prefix, f"이벤트 탐색(stim ch) 및 에포킹 (T:{EPOCH_TMIN}~{EPOCH_TMAX}s)...")
        events = mne.find_events(raw, stim_channel='stim ch', shortest_event=0, verbose=False)
        event_id_dict = {'grasp': 1, 'release': 2, 'rest': 3}
        if len(events) == 0:
            raise ValueError("mne.find_events가 'stim ch'에서 이벤트를 찾을 수 없음")
        epochs = mne.Epochs(raw, events, event_id=event_id_dict, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX, baseline=None, preload=True, verbose=False)
        if len(epochs) == 0:
            raise ValueError("Epoch 생성 실패 (이벤트 1,2,3이 없음)")

        # 9. 스마트 QC (Global Only + 100uV Count)
        epochs_clean, qc_report_dict = smart_qc(epochs, pid, day, task_type, log_prefix)
        # QC 리포트는 원래 Cache 폴더에 저장
        save_qc_report(qc_report_dict, qc_cache_dir) 
        _log(log_prefix, f"개별 QC 리포트 저장 완료: {os.path.basename(qc_cache_dir)}/qc_summary_{pid}_{day}_{task_type}.csv")
        if len(epochs_clean) < 5: 
            raise ValueError(f"최종 Epoch 개수 부족 (N={len(epochs_clean)})")

        # --- [수정] v34: TFR 계산 대신 Epochs 저장 ---
        t_save_epo_start = time.time()
        _log(log_prefix, f"최종 Epochs 데이터 저장 중 -> {os.path.basename(cache_path_epochs_fif)}")
        epochs_clean.save(cache_path_epochs_fif, overwrite=True, verbose=False)
        _log(log_prefix, "최종 Epochs 데이터 저장 완료.", t_save_epo_start)
        # ---------------------------------------------
        
        _log(log_prefix, f"완료.", t_start_total)
        return log_prefix, "success"

    except Exception as e:
        _log(log_prefix, f"[FATAL] 처리 실패: {e}")
        # 오류 시 생성된 Epochs 캐시 파일 삭제 시도
        if os.path.exists(cache_path_epochs_fif): 
            os.remove(cache_path_epochs_fif)
        return log_prefix, f"error: {e}"
        
    finally:
        # 11. 메모리 명시적 해제
        try:
            del raw
            del epochs
            del epochs_clean 
            # del tfr # 제거됨
            del raw_ica 
            del raw_eog_find 
            del eog_epochs 
            gc.collect()
        except Exception:
            pass 

# [수정] v34: main 함수 로직 변경
def main():
    """
    모든 파일 쌍에 대해 전처리 및 최종 Epochs 캐시 생성
    """
    print("="*50)
    print("EEG Cleaned Epochs 캐시 생성 스크립트 (v34)") # <-- 스크립트 이름/버전 변경
    print(f"데이터 폴더: {DATA_DIR}")
    print(f"Epochs 캐시 폴더: {QC_CACHE_DIR}") # <-- 경로 이름 변경
    print(f"QC 리포트 폴더: {QC_CACHE_DIR}") # <-- 경로 이름 변경
    print(f"병렬 작업자 수: {MAX_WORKERS}")
    print(f"다운샘플링: {TARGET_SFREQ} Hz") 
    print(f"QC 방식: Global Rejection Only (Autoreject 제거됨)") 
    print(f"ICA EOG 설정: TopK={ICA_EOG_TOP_K}, FallbackTh={ICA_EOG_FALLBACK_THRESH}, Max%={ICA_EOG_MAX_PERCENT*100:.0f}%")
    print(f"처리 대상 환자: {PATIENTS_TO_PROCESS}")
    print("="*50)
    
    file_pairs = get_file_pairs(TRAIN_DIR, REHAB_DIR)
    
    if not file_pairs:
        print("[ERROR] 처리할 'Train'/'Rehab' 파일 쌍을 찾을 수 없습니다.")
        return

    tasks = []
    skipped_pairs = 0 
    for pair in file_pairs:
        if pair['patient'] in PATIENTS_TO_PROCESS:
            # [수정] v34: process_and_save_epochs 함수로 전달하는 인자 변경
            tasks.append((pair['patient'], pair['day'], "Train", pair['Train'], QC_CACHE_DIR, QC_CACHE_DIR))
            tasks.append((pair['patient'], pair['day'], "4Rehab", pair['Rehab'], QC_CACHE_DIR, QC_CACHE_DIR))
        else:
             skipped_pairs += 1 
             
    if skipped_pairs > 0:
         print(f"[알림] 지정되지 않은 환자에 대한 파일 쌍 {skipped_pairs}개는 건너<0xEB><0x9A><0xA9>니다.")

    if not tasks:
        print("[ERROR] 지정된 환자에 대한 처리할 파일 작업이 없습니다.")
        return

    print(f"총 {len(tasks)//2} 쌍 (지정된 환자), {len(tasks)}개 파일 작업 시작...")
    
    results = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # [수정] v34: 호출 함수 및 인자 변경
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
                print(f"--- 작업 완료 ({i+1}/{len(tasks)}) ---")
            except Exception as e:
                _log(log_prefix, f"[FATAL-POOL] 작업자 풀 오류: {e}")
                results[log_prefix] = f"error_pool: {e}"

    print("\n" + "="*50)
    print("모든 작업 완료. 요약:")
    print("="*50)
    
    status_counts = pd.Series(results.values()).value_counts()
    for status, count in status_counts.items():
        if 'error' in status.lower():
            print(f"  [오류] {status}: {count}개")
        elif 'skipped' in status:
            print(f"  [스킵] {status}: {count}개")
        else:
            print(f"  [성공] {status}: {count}개")
            
    print(f"\n[알림] 최종 전처리된 에포크 데이터(*-epo.fif)가 다음 위치에 저장되었습니다:") # <-- 경로 이름 변경
    print(QC_CACHE_DIR)
    print("\n[알림] 개별 QC 리포트(qc_summary_*.csv)가 다음 위치에 저장되었습니다:")
    print(QC_CACHE_DIR)
    print("모든 CSV 파일을 취합하려면 별도의 스크립트(combine_qc_reports.py)를 사용하세요.") 
    print("\n[주의] 이 결과는 Global Rejection만 적용되었습니다. Autoreject(보간/Local 제거)는 수행되지 않았습니다.") 
    print("="*50)

if __name__ == "__main__":
    main()