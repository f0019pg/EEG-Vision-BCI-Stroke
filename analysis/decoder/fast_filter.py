"""v1: Batched linear-convolution equivalent of two MNE default FIR operations.

No change to filter design, edge padding, phase or cropping is intended.
Only phase='zero', pad='reflect_limited', FIR float64 input is supported.
MNE uses overlap-add FFTs; full convolution changes floating-point operation
order, not the filter. Near-zero values need not meet an elementwise tolerance
of 1e-14 when raw EEG has large DC offsets. Validation therefore records both
elementwise errors and relative L2 errors, requiring signal and OAS relative
L2 error below 1e-11 and maximum absolute error below 1e-9 in tested units.
Production callers compare each batch against the scalar MNE implementation.
"""
from functools import lru_cache
import numpy as np
import mne
from scipy.fft import rfft, irfft, next_fast_len

VERSION = '1.0.0-full-convolution'


@lru_cache(maxsize=8)
def filter_coefficients(sfreq=250, n_times=750):
    """Use MNE itself to design the identical notch and band-pass FIRs."""
    sample = np.zeros(n_times, dtype=np.float64)
    freqs = np.array([60., 120.])
    widths = freqs / 200.
    lows = freqs - widths / 2. - .5
    highs = freqs + widths / 2. + .5
    notch = mne.filter.create_filter(
        sample, sfreq, l_freq=highs, h_freq=lows,
        l_trans_bandwidth=.5, h_trans_bandwidth=.5,
        method='fir', phase='zero', fir_window='hamming',
        fir_design='firwin', verbose=False)
    band = mne.filter.create_filter(
        sample, sfreq, l_freq=4., h_freq=35., method='fir',
        phase='zero', fir_window='hamming', fir_design='firwin', verbose=False)
    return notch, band


@lru_cache(maxsize=16)
def _kernel_fft(sfreq, n_times, which):
    h = filter_coefficients(sfreq, n_times)[which]
    edge = max(min(len(h), n_times) - 1, 0)
    n_full = n_times + 2 * edge + len(h) - 1
    n_fft = next_fast_len(n_full, real=True)
    return rfft(h, n=n_fft), n_fft, edge, edge + (len(h) - 1) // 2


def _apply_fir(x, sfreq, which):
    n = x.shape[-1]
    h_fft, n_fft, edge, shift = _kernel_fft(sfreq, n, which)
    if edge:
        extended = np.concatenate([
            2 * x[..., :1] - x[..., edge:0:-1],
            x,
            2 * x[..., -1:] - x[..., -2:-edge-2:-1]], axis=-1)
    else:
        extended = x
    spectrum = rfft(extended, n=n_fft, axis=-1, workers=1)
    spectrum *= h_fft
    filtered = irfft(spectrum, n=n_fft, axis=-1, workers=1)
    return filtered[..., shift:shift+n].copy()


def filter_notch_bandpass(x, sfreq=250):
    """Equivalent to notch_filter(60,120), then filter_data(4,35)."""
    x = np.asarray(x)
    if x.dtype != np.float64:
        raise TypeError('This verified implementation requires float64 input.')
    return _apply_fir(_apply_fir(x, sfreq, 0), sfreq, 1)

