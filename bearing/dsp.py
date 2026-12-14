"""Signal processing shared by the PC pipeline and the firmware.

Everything here is written so that the C implementation in
``firmware/components/bearing_dsp`` can reproduce it step by step in float32:
a Butterworth high-pass as cascaded biquads, a squared envelope, a Hann-windowed
real FFT, and a handful of features. Tests compare both implementations on the
same vectors.

Method: the squared-envelope spectrum is the standard tool for localized bearing
faults (Randall & Antoni, 2011, Mechanical Systems and Signal Processing 25(2),
485-520). Squaring a high-passed signal moves the impact repetition rate to
baseband; only the band below ``ENV_MAX_HZ`` is inspected, which lies well under
the high-pass corner, so the high-frequency products of squaring do not mix in.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import config

WINDOW_SECONDS = 0.256   # same duration at every sampling rate
HP_CORNER_HZ = 1000.0    # removes shaft harmonics and structural low-frequency content
HP_ORDER = 4             # two biquad sections
ENV_MAX_HZ = 500.0       # envelope band inspected for fault lines
HARMONICS = 3            # 1x..3x of each characteristic frequency
SEARCH_HZ = 4.0          # +/- tolerance around each expected line (speed slip, resolution)


def window_length(fs: int) -> int:
    return int(round(WINDOW_SECONDS * fs))


def resample(x: np.ndarray, fs_out: int, fs_in: int = config.FS_RAW) -> np.ndarray:
    """Anti-aliased rate change, standing in for a lower-rate sensor + ADC."""
    if fs_out == fs_in:
        return x.astype(np.float32)
    from math import gcd
    g = gcd(fs_out, fs_in)
    return signal.resample_poly(x, fs_out // g, fs_in // g).astype(np.float32)


def highpass_sos(fs: int) -> np.ndarray:
    return signal.butter(HP_ORDER, HP_CORNER_HZ, btype="highpass", fs=fs, output="sos").astype(np.float32)


def highpass(x: np.ndarray, fs: int) -> np.ndarray:
    """Continuous (stateful) filtering of a whole recording, as the device does on its stream."""
    return signal.sosfilt(highpass_sos(fs), x.astype(np.float32)).astype(np.float32)


def segment(x: np.ndarray, n: int, skip: int = 0) -> np.ndarray:
    """Non-overlapping windows; ``skip`` drops the filter start-up transient."""
    x = x[skip:]
    k = len(x) // n
    return x[: k * n].reshape(k, n)


def squared_envelope_spectrum(w_hp: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude spectrum of the mean-removed squared signal, Hann window."""
    n = w_hp.shape[-1]
    env = w_hp.astype(np.float32) ** 2
    env = env - env.mean(axis=-1, keepdims=True)
    hann = np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(env * hann, axis=-1)).astype(np.float32) / n
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    return freqs, spec


def time_features(w: np.ndarray) -> np.ndarray:
    """RMS, kurtosis, crest factor, skewness of each window (raw, not high-passed)."""
    w = w.astype(np.float64)
    mu = w.mean(axis=-1, keepdims=True)
    d = w - mu
    var = (d ** 2).mean(axis=-1)
    rms = np.sqrt((w ** 2).mean(axis=-1))
    kurt = (d ** 4).mean(axis=-1) / np.maximum(var ** 2, 1e-24)
    skew = (d ** 3).mean(axis=-1) / np.maximum(var ** 1.5, 1e-24)
    crest = np.abs(w).max(axis=-1) / np.maximum(rms, 1e-12)
    return np.stack([rms, kurt, crest, skew], axis=-1).astype(np.float32)


def envelope_features(w_hp: np.ndarray, fs: int, shaft_hz: float) -> np.ndarray:
    """Envelope-spectrum line strength at shaft, BPFO and BPFI harmonics.

    Each value is the peak within +/- SEARCH_HZ of k*f, divided by the median of
    the envelope spectrum between 0 and ENV_MAX_HZ (a robust noise floor), then
    log-scaled. Returns 3 * HARMONICS values per window.
    """
    freqs, spec = squared_envelope_spectrum(w_hp, fs)
    band = (freqs > 0) & (freqs <= ENV_MAX_HZ)
    floor = np.median(spec[..., band], axis=-1)
    orders = config.characteristic_orders()
    out = []
    for f0 in (shaft_hz, orders["bpfo"] * shaft_hz, orders["bpfi"] * shaft_hz):
        for k in range(1, HARMONICS + 1):
            sel = np.abs(freqs - k * f0) <= SEARCH_HZ
            peak = spec[..., sel].max(axis=-1)
            out.append(np.log1p(peak / np.maximum(floor, 1e-20)))
    return np.stack(out, axis=-1).astype(np.float32)


FEATURE_NAMES = (
    ["rms", "kurtosis", "crest", "skewness"]
    + [f"{name}_{k}x" for name in ("shaft", "bpfo", "bpfi") for k in range(1, HARMONICS + 1)]
)


def features(w: np.ndarray, w_hp: np.ndarray, fs: int, shaft_hz: float) -> np.ndarray:
    return np.concatenate([time_features(w), envelope_features(w_hp, fs, shaft_hz)], axis=-1)
