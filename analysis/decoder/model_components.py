"""Preprocessing, window QC and model components of the operational decoder."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.base import BaseEstimator, TransformerMixin
from mne.decoding import CSP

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
        return np.stack(out, axis=1)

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
