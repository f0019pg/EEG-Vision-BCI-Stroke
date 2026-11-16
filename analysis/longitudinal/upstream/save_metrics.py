# -*- coding: utf-8 -*-
"""
2_save_metrics.py  (v15)

TFR

decim=1 (혹은 2→1.5배만 느려져도 충분하면 그대로 유지하되, 아래 평활 추가)

n_cycles = np.maximum(3, freqs*0.75) 또는 저주파 가중(예: 4–12 Hz 구간 5~7사이클, 13–30 Hz 6~8사이클)로 조정.

(옵션) TFR 계산 후 시간/주파수 축에 가우시안 평활(σ_time=1–2 샘플, σ_freq=1 빈) 적용해서 컬러맵 계단 완화.
*ERSPsrc 저장형식
-astype('float16') → float32로 변경 (디스크↑, 시각화 밴딩↓).
PSD/TopomapDiff
method='welch' 유지 시 n_fft=512, n_overlap=0.5*512로 (주파수해상도/평균 안정성↑).
또는 psd_multitaper(bandwidth=4)로 교체(속도 소폭↓, 스무스한 스펙트럼).
MU 억제 창
MU_TIME_RANGE=(0.3,1.8)로 미세 조정(온셋 아티팩트 회피). 필요한 경우 세션 길이에 따라 0.2–2.0 s 가변.
*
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

# ROI 채널 묶음 (HydroCel-128 이름 기준)
ROI_CHANNELS = {
    'Frontal':   {'Left':['E23','E19','E20','E28','E27','E24'], 'Right':['E4','E3','E123','E117','E118','E124']},
    'Central':   {'Left':['E35','E29','E30','E42','E41','E36'], 'Right':['E111','E110','E103','E93','E105','E104']},
    'Parietal':  {'Left':['E47','E53','E60','E59','E51','E52'], 'Right':['E86','E98','E97','E91','E85','E92']},
    'Occipital': {'Left':['E65','E66','E71','E74','E69','E70'], 'Right':['E84','E90','E89','E82','E76','E83']},
}

# ---- ERD/TFR/PSD 설정 ----
ERD_ROI = 'Central'
TFR_METHOD = 'morlet'
TFR_FREQS = np.arange(4, 46, 1)
TFR_N_CYCLES = np.where(TFR_FREQS <= 12, 6, 7)
TFR_TIME_BW = 4.0      # DPSS time-bandwidth (권장)
TFR_DECIM = 1          # 시간해상도 유지

PSD_METHOD = 'welch'
PSD_FMIN, PSD_FMAX = 8, 30
PSD_N_FFT = 512
PSD_N_OVERLAP = int(PSD_N_FFT * 0.5)
TOPO_FREQ_RANGE = (8, 30)

# ---- 밴드 정의(Topomap용) ----
BANDS = {
    "LowALpha": (8, 10), "HighAlpha": (10, 12),
    "LowBeta": (12, 20),
    "HighBeta": (20, 30),
}
# ---- Mu suppression 라인 기본 구간(시각화에서 바꿔 쓰면 됨) ----
MU_FREQ_RANGE = (8, 12)
MU_TIME_RANGE = (0.0, 1.5)
MU_ROIS = ['Central']

CALC_N_JOBS = int(CFG.get('calculation_jobs', 4))
# ===================== Entropy 확장 (Task × ROI(4) × Band) =====================
# 저장 키 형식:
#   SampEn_<Task>_<ROI>-<Hemi>_<Band>
#   PermEn_<Task>_<ROI>-<Hemi>_<Band>
# 예: SampEn_Grasp_Central-Impaired_Mu

# 밴드 세트 (원하면 추가 가능)
ENT_BANDS= BANDS
# 엔트로피 하이퍼파라미터
ENT_SAMPEN_M       = 2
ENT_SAMPEN_R_RATIO = 0.2     # r = 0.2 * signal_std
ENT_PERMEN_ORDER   = 3
ENT_PERMEN_DELAY   = 1

def _bandpass_copy(epochs, f1, f2):
    """Epochs를 건드리지 않고 복사본에 band-pass. epochs가 None/빈 경우 None."""
    if epochs is None or len(epochs) == 0:
        return None
    return epochs.copy().filter(f1, f2, fir_design='firwin', n_jobs=1, verbose=False)

def _sampen_vec(X, m=ENT_SAMPEN_M, r=None):
    """(trials,) 또는 (n_trials, n_samples) array-like 벡터들의 SampEn 평균."""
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
    """(trials,) 또는 (n_trials, n_samples) array-like 벡터들의 PermEn 평균(정규화)."""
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
    선택 채널의 각 trial time-series를 모아 리스트로 반환.
    반환: list[np.ndarray 1D], 길이 = n_trials. (trial별 채널 평균)
    """
    import numpy as np
    if epochs is None or len(epochs)==0: return []
    picks = [i for i, ch in enumerate(epochs.ch_names) if ch in roi_ch_names]
    if not picks: return []
    # data: (n_epochs, n_channels, n_times)
    data = epochs.get_data()[:, picks, :]
    trial_mean = np.nanmean(data, axis=1)  # (n_epochs, n_times) — trial마다 채널 평균
    return [trial_mean[i] for i in range(trial_mean.shape[0])]

def compute_entropy_for_tasks_and_bands(ep_grasp, ep_release, ep_rest, roi_channels, condition_tag):
    """
    Task×ROI(4)×Band별 SampEn/PermEn 값을 dB 차이처럼 'Task - Rest'로 저장.
      - ep_grasp/release/rest: mne.Epochs 또는 None
      - roi_channels: 기존 ROI_CHANNELS 딕셔너리(ROI→{'Left':[], 'Right':[]})
      - condition_tag: 'Offline' 또는 'Online' 같은 문자열 (키에는 직접 쓰지 않음)
    반환: dict
    """
    import numpy as np
    out = {}

    TASKS = []
    if ep_grasp   is not None and len(ep_grasp)>0:   TASKS.append(("Grasp",   ep_grasp))
    if ep_release is not None and len(ep_release)>0: TASKS.append(("Release", ep_release))
    if ep_rest    is None   or  len(ep_rest)==0:     return out  # rest 없으면 계산 불가

    # 밴드별로 band-pass → ROI trial series 추출 → SampEn/PermEn 계산
    for band_name, (f1,f2) in ENT_BANDS.items():
        ep_rest_b = _bandpass_copy(ep_rest, f1, f2)
        # ROI 4종
        for roi in ("Frontal", "Central", "Parietal", "Occipital"):
            for side, hemi_label in (("Left","Impaired"), ("Right","Intact")):
                chs = roi_channels.get(roi, {}).get(side, [])
                rest_trials = _epochs_to_roi_arrays(ep_rest_b, chs) if chs else []
                if len(rest_trials)==0:
                    rest_sampen = rest_permen = np.nan
                else:
                    rest_sampen = _sampen_vec(rest_trials)
                    rest_permen = _permen_vec(rest_trials)

                # 각 Task
                for task_name, ep_task in TASKS:
                    ep_task_b = _bandpass_copy(ep_task, f1, f2)
                    task_trials = _epochs_to_roi_arrays(ep_task_b, chs) if chs else []
                    if len(task_trials)==0:
                        sampen_task = permen_task = np.nan
                    else:
                        sampen_task = _sampen_vec(task_trials)
                        permen_task = _permen_vec(task_trials)

                    # 저장: Task - Rest (값 자체는 스칼라)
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
    # 동일 day 중복 제거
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
    좌우 대칭 스왑 매핑 생성 (GSN-HydroCel-128 기준).
    - midline(|x|<tol_midline) 채널은 자기 자신 유지
    - mirror(-x,y,z) 최근접이 tol_mirror 이내일 때만 후보 인정
    - A→B, B→A 상호 일치할 때만 스왑 허용 (아니면 자기 자신 유지)
    - 두 소스가 같은 타깃을 가리키면 그 쌍은 취소 (bijection 보장)
    """
    try:
        mont = mne.channels.make_standard_montage('GSN-HydroCel-128')
        pos = mont.get_positions()['ch_pos']
    except Exception as e:
        print(f"[ERROR] montage load failed: {e}")
        return None

    # 신뢰 높은 수동 페어(필요시 추가/수정 가능)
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

    # 자동 후보: mirror 최근접 + 허용오차
    auto_partner = {}
    for a in used:
        xa,ya,za = coords[a]
        if abs(xa) < tol_midline:
            auto_partner[a] = a  # midline은 자기 자신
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
            auto_partner[a] = a  # 애매하면 스왑 보류

    # 상호 일치 강제
    for a in list(auto_partner.keys()):
        b = auto_partner[a]
        if a == b:
            continue
        if auto_partner.get(b, b) != a:
            auto_partner[a] = a  # 상호 불일치면 취소

    # 최종 매핑: 수동 우선 적용, 없으면 auto
    mapping = {}
    used_set = set(used)
    for a in used:
        if prefer_manual and (a in manual_pairs) and (manual_pairs[a] in used_set):
            mapping[a] = manual_pairs[a]
        else:
            mapping[a] = auto_partner[a]

    # 전단사(bijection) 보장: 한 타깃에 두 소스가 몰리면 취소
    target2src = {}
    for a,b in list(mapping.items()):
        if a == b:
            continue
        if b in target2src and target2src[b] != a:
            # 중복 타깃 → 양쪽 취소(자기 자신 유지)
            prev = target2src[b]
            mapping[a] = a
            mapping[prev] = prev
        else:
            target2src[b] = a

    # 감사 로그
    n_swap = sum(1 for a,b in mapping.items() if a != b)
    print(f"[FlipMap] total={len(mapping)}, swapped={n_swap}, self={len(mapping)-n_swap}")
    return mapping

def flip_data_channels_mne(epochs, log_prefix):
    _log(log_prefix, "우측 손상 환자: 좌우 반전 중…")
    epochs = epochs.copy()
    mapping = get_channel_mapping_for_flip(epochs.ch_names)
    if mapping is None:
        _log(log_prefix, "[ERROR] 채널 매핑 실패. 스킵.")
        return epochs

    # 1) 임시 이름으로 충돌 회피
    tmp_map = {}
    for src, dst in mapping.items():
        if src == dst:  # midline 등
            continue
        tmp_map[src] = f"{src}__TMP__"
    try:
        if tmp_map:
            epochs.rename_channels(tmp_map)
    except Exception as e:
        _log(log_prefix, f"[ERROR] 1차 임시 리네임 실패: {e}")
        return epochs

    # 2) 최종 목적지 이름으로 리네임
    final_map = {}
    for src, dst in mapping.items():
        if src == dst:
            continue
        final_map[f"{src}__TMP__"] = dst
    try:
        if final_map:
            epochs.rename_channels(final_map)
        # 정렬
        new_names = sorted(epochs.ch_names)
        epochs.reorder_channels(new_names)
    except Exception as e:
        _log(log_prefix, f"[ERROR] 2차 최종 리네임 실패: {e}")
        return epochs

    return epochs

def compute_psd(epochs, fmin, fmax, n_fft, n_overlap, n_jobs, log_prefix):
    picks_eeg = mne.pick_types(epochs.info, eeg=True)
    if len(picks_eeg)==0: _log(log_prefix,"[ERROR] EEG 채널 없음."); return None,None,None
    try:
        spec = epochs.compute_psd(method=PSD_METHOD, fmin=fmin,fmax=fmax,
                                  n_fft=n_fft, n_overlap=n_overlap,n_jobs=n_jobs,
                                  average='mean', picks='eeg', verbose=False)
        psd, freqs = spec.get_data(return_freqs=True)
        chn = spec.ch_names
        if psd.ndim==3: psd = np.nanmean(psd, axis=0)  # (n_ch,n_freq)
        return psd, freqs, chn
    except Exception as e:
        _log(log_prefix, f"[ERROR] PSD 실패: {e}")
        return None,None,None

def compute_tfr(epochs, freqs, n_cycles, n_jobs):
    try:
        tfr = epochs.compute_tfr(
        method='multitaper',
        freqs=freqs, n_cycles=n_cycles,
        time_bandwidth=TFR_TIME_BW,   # ★ 추가
        use_fft=True, return_itc=False, average=True,
        decim=TFR_DECIM, output='power', picks='eeg',
        n_jobs=n_jobs, verbose=False
    )
        return tfr
    except Exception as e:
        _log("ComputeTFR", f"[ERROR] TFR 실패: {e}"); return None

def ensure_reorder_like(current_epochs, example_info, log_prefix):
    if current_epochs.ch_names != example_info['ch_names']:
        try:
            current_epochs.reorder_channels(example_info['ch_names'])
        except Exception as e_reorder:
            try:
                common = list(set(current_epochs.ch_names) & set(example_info['ch_names']))
                current_epochs.pick([ch for ch in example_info['ch_names'] if ch in common])
            except Exception as e_pick:
                _log(log_prefix, f"[ERROR] 채널 정렬 실패: {e_reorder}/{e_pick}")
                return None
    if len(current_epochs.ch_names) != len(example_info['ch_names']):
        _log(log_prefix, f"[ERROR] 채널 수 불일치 ({len(current_epochs.ch_names)} vs {len(example_info['ch_names'])})")
        return None
    return current_epochs


def main():
    _log("Main","스크립트 시작 (v15: day dedupe + Rest TFR cache)")
    _log("Main", f"입력: {CACHE_DIR}")
    _log("Main", f"출력: {METRICS_CACHE_DIR}")

    patient_sessions = get_patient_sessions(CACHE_DIR, PATIENTS_TO_PROCESS)
    if not patient_sessions:
        print("[오류] 캐시 epo 파일을 찾지 못함."); return

    # 표준 Info 로드
    example_info=None
    try:
        first_pid = PATIENTS_TO_PROCESS[0]; first_day = patient_sessions[first_pid][0]
        pth = os.path.join(CACHE_DIR, f"{first_pid}_{first_day}_Train-epo.fif")
        if not os.path.exists(pth): pth = os.path.join(CACHE_DIR, f"{first_pid}_{first_day}_4Rehab-epo.fif")
        _log("Main", f"표준 Info 로드: {os.path.basename(pth)}")
        ex = mne.read_epochs(pth, preload=False, verbose=False); example_info=ex.info.copy(); del ex
        if first_pid in RIGHT_HEM_IMPAIRED_PIDS:
            flip_map = get_channel_mapping_for_flip(example_info['ch_names'])
            if flip_map:
                example_info.rename_channels(flip_map)
                sorted_names = sorted(example_info.ch_names)
                example_info = mne.pick_info(example_info, mne.pick_channels(example_info.ch_names, include=sorted_names, ordered=True))
    except Exception as e:
        _log("Main", f"[FATAL] 표준 Info 실패: {e}"); return

    n_processed=n_skipped=0
    for pid, days in patient_sessions.items():
        _log("Main", f"환자 처리: {pid} ({len(days)} 세션)")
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
                    _log(tag, "기존 NPZ 존재 → 스킵")
                    n_skipped+=1; continue

                epo_path = os.path.join(CACHE_DIR, f"{tag}-epo.fif")
                if not os.path.exists(epo_path):
                    _log(tag, "epo.fif 없음 → 스킵"); continue

                try:
                    epochs = mne.read_epochs(epo_path, preload=True, verbose=False)
                    if needs_flip: epochs = flip_data_channels_mne(epochs, tag)
                    epochs = ensure_reorder_like(epochs, example_info, tag)
                    if epochs is None: continue

                    # 이벤트 분리
                    ep_rest   = epochs['rest']    if 'rest' in epochs.event_id else None
                    ep_grasp  = epochs['grasp']   if 'grasp' in epochs.event_id else None
                    ep_release= epochs['release'] if 'release' in epochs.event_id else None
                    if ep_rest is None or len(ep_rest)==0: _log(tag,"[WARN] Rest 없음 → 스킵"); continue
                    if (ep_grasp is None or len(ep_grasp)==0) and (ep_release is None or len(ep_release)==0):
                        _log(tag,"[WARN] Task 없음 → 스킵"); continue

                    # 세션 메타
                    out = dict(patient=pid, day=day, task_type_flag=task_flag, condition=cond,
                               phase=phase, session_index=sess_idx)

                    # 공통 PSD (Task ALL 기준)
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

                    # ---- Rest TFR 캐시(세션당 1회) ----
                    tfr_r_cached = compute_tfr(ep_rest, TFR_FREQS, TFR_N_CYCLES, CALC_N_JOBS)
                    if tfr_r_cached is None:
                        _log(tag, "[WARN] TFR(Rest) 실패"); continue

                    # ---- TFR & 파생 지표: per Task(Grasp/Release/AllTask) 저장 ----
                    TASKS = []
                    if ep_grasp  is not None and len(ep_grasp)>0:  TASKS.append(("Grasp", ep_grasp))
                    if ep_release is not None and len(ep_release)>0: TASKS.append(("Release", ep_release))
                    if ep_all    is not None and len(ep_all)>0:      TASKS.append(("AllTask", ep_all))

                    # TFR 메타(공통) 저장용
                    tfr_meta_written = False

                    for task_name, ep_task in TASKS:
                        tfr_r = tfr_r_cached                               # 재사용
                        tfr_t = compute_tfr(ep_task, TFR_FREQS, TFR_N_CYCLES, CALC_N_JOBS)
                        if tfr_t is None: _log(tag, f"[WARN] TFR(Task) 실패({task_name})"); continue
                        if tfr_t.data.shape != tfr_r.data.shape or tfr_t.ch_names != tfr_r.ch_names:
                            _log(tag, f"[WARN] TFR shape mismatch({task_name})"); continue

                        eps=1e-20
                        # ---- (신규) ERSPsrc 원본: log-power ----
                        logp_task = np.log10(tfr_t.data + eps)  # [n_ch, n_freq, n_time]
                        logp_rest = np.log10(tfr_r.data + eps)  # [n_ch, n_freq, n_time]

                        # ---- diff dB: Task dB − Rest dB ----
                        diff_db = 10*np.log10(tfr_t.data+eps) - 10*np.log10(tfr_r.data+eps)  # [n_ch,n_freq,n_time]
                        ch_names_tfr = tfr_t.ch_names
                        freqs = tfr_t.freqs.astype('float32'); times = tfr_t.times.astype('float32')

                        # 메타 저장(한 번만)
                        if not tfr_meta_written:
                            out['TFR_freqs'] = freqs
                            out['TFR_times'] = times
                            out['ch_names'] = np.array(ch_names_tfr)
                            tfr_meta_written = True

                        # --- ERSP(ROI×Hemi 전체 저장) & ERSPsrc 저장 ---
                        for roi in ROI_CHANNELS.keys():
                            for side, hemi_label in [('Left','Impaired'), ('Right','Intact')]:
                                roi_key = f"{roi}-{hemi_label}"
                                chans = ROI_CHANNELS[roi][side]
                                picks = [i for i,ch in enumerate(ch_names_tfr) if ch in chans]
                                if not picks: continue

                                # ERSP: Task dB − Rest dB
                                roi_mat = np.nanmean(diff_db[picks, ...], axis=0)  # [n_freq,n_time]
                                out[f"ERSP_{roi_key}_{task_name}"] = roi_mat.astype('float32')

                                # ERSPsrc: ROI 평균 log-power(Task/Rest) (float16로 압축)
                                roi_task_src = np.nanmean(logp_task[picks, ...], axis=0).astype('float32')
                                roi_rest_src = np.nanmean(logp_rest[picks, ...], axis=0).astype('float32')
                                out[f"ERSPsrc_{roi_key}_{task_name}"] = roi_task_src
                                rest_key = f"ERSPsrc_{roi_key}_Rest"
                                if rest_key not in out:
                                    out[rest_key] = roi_rest_src

                        # --- ERD 라인(Central-Left→Impaired, Central-Right→Intact) ---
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

                        # --- Mu Supp 스칼라(ROI=Central/Parietal) ---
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
                            # --- Entropy: Task × ROI(4) × Band 저장 ---
                                entropy_dict = compute_entropy_for_tasks_and_bands(
                                    ep_grasp, ep_release, ep_rest, ROI_CHANNELS, tag  # tag='Offline'/'Online'
                                )
                                out.update(entropy_dict)


                        # --- TopoTS(밴드별 채널×시간) ---
                        for bname, (f1,f2) in BANDS.items():
                            fmask = (freqs>=f1) & (freqs<=f2)
                            if not np.any(fmask): continue
                            ch_time = np.nanmean(diff_db[:, fmask, :], axis=1).astype('float32')  # [n_ch, n_time]
                            out[f"TopoTS_{bname}_data_{task_name}"] = ch_time
                        out["TopoTS_times"] = times
                        out["TopoTS_ch_names"] = np.array(ch_names_tfr)

                    # 저장
                    if out:
                        np.savez_compressed(npz_path, **out)
                        _log(tag, f"지표 저장 완료 → {os.path.basename(npz_path)}")
                        n_processed += 1
                except Exception as e:
                    _log(tag, f"[ERROR] 세션 처리 실패: {e}"); continue

        gc.collect()

    print("\n"+"="*60)
    print("모든 지표 계산 완료")
    print(f"새로 저장: {n_processed} / 스킵: {n_skipped}")
    print("저장 폴더:", METRICS_CACHE_DIR)
    print("="*60)

if __name__ == "__main__":
    main()
