# =============================
# File: Linux_util_ver1_.py  (RT rest-6s FP + grasp/release rules + CAR)
# - extract_epochs_rt_grasp_release_epochfirst():
#     * grasp:   [label_grasp - 1.0s, label_move)
#     * release: [label_release - 1.0s, label_rest)
#     * 1.0s windows, 0.1s step, meta retained
# - extract_epochs_rt_rest_fixed6s_epochfirst(): REST cue부터 고정 6초 세그먼트로 FP 평가용 창 생성
# - _preprocess_single_window(): mirror-pad → notch(60/120) → bandpass(4–35) → CAR → depad → resample→128 Hz
# - QC helpers: window-level ptp z, flat_frac, hf_ratio
# =============================

import os, numpy as np
import mne
from scipy.signal import sosfiltfilt, welch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from pyriemann.tangentspace import TangentSpace
from mne import pick_types, find_events, create_info, Epochs
from mne.io import RawArray

# ---------------------- FBCSP utils ----------------------
class FilterBank(TransformerMixin, BaseEstimator):
    def __init__(self, sfreq, bands=((4,8),(8,13),(13,35)), order=4):
        self.sfreq = sfreq; self.bands = bands; self.order = order
        self.sos_ = []
    def fit(self, X, y=None):
        from scipy.signal import butter
        self.sos_ = [butter(self.order, [l/(self.sfreq/2), h/(self.sfreq/2)], btype='band', output='sos')
                     for (l,h) in self.bands]
        return self
    def transform(self, X):
        out = []
        for sos in self.sos_:
            Xf = sosfiltfilt(sos, X, axis=2)
            out.append(Xf)
        return np.stack(out, axis=1)  # (n_epochs, n_bands, ch, time)

class FBCSP(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=2, reg='ledoit_wolf'):
        self.n_components = n_components; self.reg = reg
    def fit(self, X, y):
        from mne.decoding import CSP
        self.csps_ = []
        for b in range(X.shape[1]):
            try:
                c = CSP(n_components=self.n_components, reg=self.reg, norm_trace=False)
            except TypeError:
                c = CSP(n_components=self.n_components, reg=self.reg)
            c.fit(X[:, b, :, :], y); self.csps_.append(c)
        return self
    def transform(self, X):
        feats = []
        for b, csp in enumerate(self.csps_):
            feats.append(csp.transform(X[:, b, :, :]))
        return np.concatenate(feats, axis=1)

# ---------------------- Marker stream helper ----------------------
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

# ---------------------- Raw loader ----------------------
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

# ---------------------- per-window preprocessing ----------------------

def _car(epoch):
    return epoch - epoch.mean(axis=0, keepdims=True)

def _preprocess_single_window(data, srate, freq_band=(4, 35), pad_sec=2.0, target_sfreq=128):
    n_ch, n_win = data.shape
    pad_n = int(round(pad_sec * srate))
    if pad_n > 0:
        left = np.fliplr(data[:, :min(pad_n, n_win)])
        right = np.fliplr(data[:, -min(pad_n, n_win):])
        x = np.concatenate([left, data, right], axis=1)
    else:
        x = data
    try:
        # x = mne.filter.notch_filter(x, Fs=srate, freqs=(60., 120.), verbose=False)
        x = mne.filter.notch_filter(x, Fs=srate, freqs=(60., 120.), method='iir', verbose=False)

    except Exception:
        pass
    l_freq, h_freq = freq_band
    x = mne.filter.filter_data(x, sfreq=srate, l_freq=l_freq, h_freq=h_freq, method="fir", verbose=False)
    x = _car(x)
    if pad_n > 0:
        x = x[:, pad_n:pad_n + n_win]
    if target_sfreq and (abs(target_sfreq - srate) > 1e-3):
        factor = srate / float(target_sfreq)
        x = mne.filter.resample(x, down=factor, npad="auto", axis=1)
    return x

# ---------------------- Train epoch-first ----------------------

def extract_epochs_epochfirst(raw, srate, class_ids, tmins, duration, freq_band=(4,35), pad_sec=0.5, target_sfreq=128):
    picks = pick_types(raw.info, eeg=True, stim=False)[:128]
    events = find_events(raw, shortest_event=1)
    if events.size == 0:
        return np.zeros((0, len(picks), 0)), np.array([]), np.array([])
    event_id = dict(task1=class_ids[0], task2=class_ids[1])
    tmax_total = max(tmins) + duration
    epochs = Epochs(raw, events, event_id=event_id, tmin=0, tmax=tmax_total,
                    picks=picks, baseline=None, preload=True, verbose=False,
                    event_repeated='drop')
    data_all = epochs.get_data()
    labels_all = epochs.events[:, -1]
    X_list, y_list, group_ids = [], [], []
    for ep_id, data_big in enumerate(data_all):
        for tmin in tmins:
            s = int(round(tmin * srate)); e = s + int(round(duration * srate))
            if e > data_big.shape[1]: continue
            win = data_big[:, s:e]
            win_pp = _preprocess_single_window(win, srate, freq_band=freq_band, pad_sec=pad_sec, target_sfreq=target_sfreq)
            X_list.append(win_pp)
            y_list.append(labels_all[ep_id])
            group_ids.append(ep_id)
    return np.array(X_list), np.array(y_list), np.array(group_ids)

# ---------------------- RT grasp/release epoching (with meta) ----------------------
def extract_epochs_rt_grasp_release_epochfirst(
    raw,
    srate,
    tmins,
    duration,
    freq_band=(4, 35),
    pad_sec=2.0,
    target_sfreq=128,
    one_sec_pre=1.0,
    use_trial_boundary=True,
    debug=False,
):
    picks = pick_types(raw.info, eeg=True, stim=False)[:128]
    ev = find_events(raw, shortest_event=1)
    if ev.size == 0:
        return (np.zeros((0, len(picks), 0)), np.array([], dtype=int), np.array([], dtype=int), dict())

    codes = set(ev[:, 2].tolist())
    is_zero_based = (len({0, 1, 2} & codes) > 0) and (10 in codes)
    is_one_based  = (len({1, 2, 3} & codes) > 0) and (11 in codes)
    if is_one_based:
        CODE_GRASP, CODE_RELEASE, CODE_REST, CODE_MOVE = 1, 2, 3, 11
        TRIAL_START = 5 if 5 in codes else None
    elif is_zero_based:
        CODE_GRASP, CODE_RELEASE, CODE_REST, CODE_MOVE = 0, 1, 2, 10
        TRIAL_START = -1 if -1 in codes else None
    else:
        raise RuntimeError(f"[RT] Unknown code scheme. seen={sorted(codes)}")
    cue_set = {CODE_GRASP, CODE_RELEASE}

    def stop_for(code_i, start_idx):
        next_cue = raw.n_times
        next_trial = raw.n_times
        for k in range(start_idx + 1, len(ev)):
            if ev[k, 2] in {CODE_GRASP, CODE_RELEASE, CODE_REST}:
                next_cue = ev[k, 0]; break
        if use_trial_boundary and (TRIAL_START is not None):
            for k in range(start_idx + 1, len(ev)):
                if ev[k, 2] == TRIAL_START:
                    next_trial = ev[k, 0]; break
        boundary = min(next_cue, next_trial)
        target_stop = CODE_MOVE if code_i == CODE_GRASP else CODE_REST
        # for k in range(start_idx + 1, len(ev)):
        #     samp_k, _, code_k = ev[k]
        #     if samp_k >= boundary: break
        #     if code_k == target_stop: return samp_k

        for k in range(start_idx + 1, len(ev)):
            samp_k, _, code_k = ev[k]
            # (수정) 목표(target_stop)를 먼저 확인해야 합니다.
            if code_k == target_stop: return samp_k
            # (수정) 그 다음에 경계(boundary)를 확인합니다.
            if samp_k >= boundary: break
        return None

    X_list, y_list, g_list = [], [], []
    end_t_list, start_t_list, trial_idx_list, cue_code_list = [], [], [], []

    trial_idx = 0
    for i in range(len(ev)):
        samp_i, _, code_i = ev[i]
        if code_i not in cue_set:
            continue
        start_samp = max(0, int(round(samp_i - one_sec_pre * srate)))
        stop_samp = stop_for(code_i, i)
        if stop_samp is None:
            if debug:
                print(f"[RT] skip (no stop) for cue {code_i} at {samp_i}")
            continue
        if stop_samp <= start_samp + int(round(duration * srate)):
            continue
        for tmin in tmins:
            s = start_samp + int(round(tmin * srate))
            e = s + int(round(duration * srate))
            if e > stop_samp or e > raw.n_times:
                continue
            data, _ = raw[picks, s:e]
            if data.shape[1] != int(round(duration * srate)):
                continue
            xw = _preprocess_single_window(data, srate, freq_band=freq_band, pad_sec=pad_sec, target_sfreq=target_sfreq)
            X_list.append(xw)
            y_list.append(int(code_i))
            g_list.append(trial_idx)
            start_rel = (s - samp_i) / float(srate)
            end_rel   = (e - samp_i) / float(srate)
            start_t_list.append(start_rel); end_t_list.append(end_rel)
            trial_idx_list.append(trial_idx); cue_code_list.append(int(code_i))
        trial_idx += 1

    if not X_list:
        return (np.zeros((0, len(picks), 0)), np.array([], dtype=int), np.array([], dtype=int), dict())

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=int)
    groups = np.asarray(g_list, dtype=int)
    meta = dict(
        win_start_rel_cue_sec=np.asarray(start_t_list, dtype=float),
        win_end_rel_cue_sec=np.asarray(end_t_list, dtype=float),
        trial_index=np.asarray(trial_idx_list, dtype=int),
        cue_code=np.asarray(cue_code_list, dtype=int),
    )
    return X, y, groups, meta

# ---------------------- NEW: RT rest (fixed 6s from label_rest) for FP ----------------------
def extract_epochs_rt_rest_fixed6s_epochfirst(
    raw,
    srate,
    duration=1.0,
    step_sec=0.1,
    freq_band=(4, 35),
    pad_sec=2.0,
    target_sfreq=128,
    rest_span_sec=6.0,
):
    picks = pick_types(raw.info, eeg=True, stim=False)[:128]
    ev = find_events(raw, shortest_event=1)
    if ev.size == 0:
        return (np.zeros((0, len(picks), 0)), np.array([], dtype=int), np.array([], dtype=int), dict())
    codes = set(ev[:, 2].tolist())
    is_zero_based = (len({0, 1, 2} & codes) > 0) and (10 in codes)
    is_one_based  = (len({1, 2, 3} & codes) > 0) and (11 in codes)
    if is_one_based:
        CODE_REST = 3
    elif is_zero_based:
        CODE_REST = 2
    else:
        raise RuntimeError(f"[RT] Unknown code scheme. seen={sorted(codes)}")

    rest_starts = [ev[i,0] for i in range(len(ev)) if ev[i,2] == CODE_REST]
    if not rest_starts:
        return (np.zeros((0, len(picks), 0)), np.array([], dtype=int), np.array([], dtype=int), dict())

    X_list, y_list, g_list = [], [], []
    start_t_list, end_t_list = [], []
    step = int(round(step_sec * srate))
    L = int(round(duration * srate))
    span = int(round(rest_span_sec * srate))

    for gi, rs in enumerate(rest_starts):
        seg_s = rs
        seg_e = min(rs + span, raw.n_times)
        if seg_e - seg_s < L:
            continue
        t = seg_s
        while t + L <= seg_e:
            data, _ = raw[picks, t:t+L]
            xw = _preprocess_single_window(data, srate, freq_band=freq_band, pad_sec=pad_sec, target_sfreq=target_sfreq)
            X_list.append(xw)
            y_list.append(CODE_REST)
            g_list.append(gi)
            start_t_list.append((t - rs) / float(srate))
            end_t_list.append((t + L - rs) / float(srate))
            t += step

    if not X_list:
        return (np.zeros((0, len(picks), 0)), np.array([], dtype=int), np.array([], dtype=int), dict())

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=int)
    groups = np.asarray(g_list, dtype=int)
    meta = dict(
        win_start_rel_rest_sec=np.asarray(start_t_list, dtype=float),
        win_end_rel_rest_sec=np.asarray(end_t_list, dtype=float),
        trial_index=np.asarray(g_list, dtype=int),
    )
    return X, y, groups, meta

# ---------------------- QC ----------------------
def _qc_feats_one_window(x_win, sfreq):
    ptp_max = np.ptp(x_win, axis=1).max()
    std_ch = x_win.std(axis=1)
    flat_frac = float(np.mean(std_ch < 1e-6))
    nper = min(256, x_win.shape[1])
    f, Pxx = welch(x_win, fs=sfreq, nperseg=nper, axis=1)
    def band(lo, hi):
        m = (f >= lo) & (f < hi)
        return Pxx[:, m].sum(axis=1).mean() + 1e-12
    low = band(4, 20); high = band(25, 45)
    hf_ratio = float(high / low)
    return dict(ptp_max=ptp_max, flat_frac=flat_frac, hf_ratio=hf_ratio)

def qc_mark_bad_windows(X, sfreq, z_ptp_thresh=6.0, flat_thresh=0.20, hf_ratio_thresh=2.5):
    if X.size == 0:
        return np.zeros((0,), dtype=bool), {}
    feats = [_qc_feats_one_window(X[i], sfreq) for i in range(X.shape[0])]
    ptp = np.array([f['ptp_max'] for f in feats])
    flat= np.array([f['flat_frac'] for f in feats])
    hfr = np.array([f['hf_ratio'] for f in feats])
    med = np.median(ptp); mad = np.median(np.abs(ptp - med)) + 1e-12
    z_ptp = 0.6745 * (ptp - med) / mad
    bad = (z_ptp > z_ptp_thresh) | (flat > flat_thresh) | (hfr > hf_ratio_thresh)
    return bad, dict(z_ptp=z_ptp, flat_frac=flat, hf_ratio=hfr)

# ---------------------- Model dict ----------------------

def get_model_dict(selected_keys='12345'):
    all_models = {
        "1": ("TS+LR",  Pipeline([('ts', TangentSpace(metric='riemann')), ('scaler', StandardScaler()), ('lr',  LogisticRegression(max_iter=1000))])),
        "2": ("TS+SVM", Pipeline([('ts', TangentSpace(metric='riemann')), ('scaler', StandardScaler()), ('svm', SVC())])),
        "3": ("TS+LDA", Pipeline([('ts', TangentSpace(metric='riemann')), ('scaler', StandardScaler()), ('lda', LinearDiscriminantAnalysis())])),
        "4": ("FBCSP+LDA", Pipeline([('fb', FilterBank(sfreq=128.0)), ('fbcsp', FBCSP(n_components=2, reg='ledoit_wolf')), ('clf', LinearDiscriminantAnalysis())])),
        "5": ("FBCSP+SVM", Pipeline([('fb', FilterBank(sfreq=128.0)), ('fbcsp', FBCSP(n_components=2, reg='ledoit_wolf')), ('clf', SVC())])),
    }
    out = {}
    for k in selected_keys:
        if k in all_models:
            name, clf = all_models[k]
            out[name] = clf
    return out

# ====== EEGNet (torch) ======
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

class EEGNet(nn.Module):
    def __init__(self, n_channels=128, n_classes=2, input_samples=128):
        super().__init__()
        self.firstconv = nn.Sequential(
            nn.Conv2d(1, 8, (1, 64), padding='same', bias=False),
            nn.BatchNorm2d(8)
        )
        self.depthwiseConv = nn.Sequential(
            nn.Conv2d(8, 16, (n_channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25)
        )
        self.separableConv = nn.Sequential(
            nn.Conv2d(16, 16, (1, 16), padding='same', bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25)
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_samples)
            feat_dim = self._feat(dummy).view(1, -1).shape[1]
        self.classify = nn.Linear(feat_dim, 2 if n_classes is None else n_classes)
    def _feat(self, x):
        x = self.firstconv(x); x = self.depthwiseConv(x); x = self.separableConv(x); return x
    def forward(self, x):
        x = self._feat(x); x = x.view(x.size(0), -1); return self.classify(x)

def _fit_one_eegnet_torch(X, y, n_ch, n_t, n_classes, epochs=30, batch_size=64, lr=1e-3):
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    y = torch.tensor(y, dtype=torch.long).to(device)
    ds = TensorDataset(X, y); dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = EEGNet(n_channels=n_ch, input_samples=n_t, n_classes=n_classes).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad(); out = model(xb); loss = loss_fn(out, yb)
            loss.backward(); opt.step()
    return model

def eval_eegnet_cv_rt_torch(Xtr, ytr, gtr, Xrt, yrt, n_splits=5, epochs=30, batch_size=64):
    import numpy as np
    uniq = np.unique(np.concatenate([ytr, yrt]))
    remap = {u:i for i,u in enumerate(uniq)}
    ytr_ = np.array([remap[v] for v in ytr], dtype=np.int64)
    yrt_ = np.array([remap[v] for v in yrt], dtype=np.int64)
    n_classes = len(uniq)
    n_ch, n_t = Xtr.shape[1], Xtr.shape[2]
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = []
    for tri, vai in skf.split(Xtr, ytr_, gtr):
        m = _fit_one_eegnet_torch(Xtr[tri], ytr_[tri], n_ch, n_t, n_classes, epochs=epochs, batch_size=batch_size)
        with torch.no_grad():
            Xv = torch.tensor(Xtr[vai], dtype=torch.float32).unsqueeze(1).to(device)
            pv = m(Xv).argmax(dim=1).cpu().numpy()
        cv_scores.append(accuracy_score(ytr_[vai], pv))
    cv_acc = float(np.mean(cv_scores)) if cv_scores else float("nan")
    mf = _fit_one_eegnet_torch(Xtr, ytr_, n_ch, n_t, n_classes, epochs=epochs, batch_size=batch_size)
    with torch.no_grad():
        Xt = torch.tensor(Xrt, dtype=torch.float32).unsqueeze(1).to(device)
        pt = mf(Xt).argmax(dim=1).cpu().numpy()
    from sklearn.metrics import accuracy_score as _acc
    rt_acc = float(_acc(yrt_, pt)) if Xrt.size else float("nan")
    return {"cv": cv_acc, "rt": rt_acc}
