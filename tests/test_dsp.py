"""Checks of the signal processing against cases with a known answer."""
import numpy as np
import pytest

from bearing import config, dsp
from bearing.synth import bearing_signal


def test_characteristic_orders_match_6203_geometry():
    o = config.characteristic_orders()
    # 6203: 8 balls, d = 6.75 mm, D = 28.55 mm, contact angle 0
    assert o["bpfo"] == pytest.approx(4 * (1 - 6.75 / 28.55), rel=1e-9)
    assert o["bpfi"] == pytest.approx(4 * (1 + 6.75 / 28.55), rel=1e-9)
    assert o["bpfo"] + o["bpfi"] == pytest.approx(config.N_BALLS)


@pytest.mark.parametrize("fs", [64000, 16000, 4000])
def test_envelope_features_find_bpfo(fs):
    shaft = 25.0
    x = bearing_signal(fs, shaft, "outer")
    n = dsp.window_length(fs)
    x_hp = dsp.highpass(x, fs)
    w_hp = dsp.segment(x_hp, n, skip=int(0.05 * fs))
    f = dsp.envelope_features(w_hp, fs, shaft).mean(0)
    names = dsp.FEATURE_NAMES[4:]
    bpfo_1x = f[names.index("bpfo_1x")]
    bpfi_1x = f[names.index("bpfi_1x")]
    assert bpfo_1x > 2.0 * bpfi_1x


def test_time_features_of_sine():
    fs, n = 4000, 800  # exactly 10 periods of 50 Hz
    w = np.sin(2 * np.pi * 50 * np.arange(n) / fs)[None].astype(np.float32)
    rms, kurt, crest, skew = dsp.time_features(w)[0]
    assert rms == pytest.approx(1 / np.sqrt(2), rel=1e-2)
    assert kurt == pytest.approx(1.5, rel=2e-2)
    assert crest == pytest.approx(np.sqrt(2), rel=1e-2)
    assert abs(skew) < 1e-2


def test_resample_keeps_duration():
    x = np.random.default_rng(0).standard_normal(64000).astype(np.float32)
    assert len(dsp.resample(x, 16000)) == 16000
    assert len(dsp.resample(x, 4000)) == 4000


def test_segment_is_non_overlapping():
    x = np.arange(10, dtype=np.float32)
    w = dsp.segment(x, 3, skip=1)
    assert w.tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


@pytest.mark.parametrize("fs", [16000, 4000])
def test_envelope_features_find_bpfi(fs):
    shaft = 25.0
    x = bearing_signal(fs, shaft, "inner")
    n = dsp.window_length(fs)
    w_hp = dsp.segment(dsp.highpass(x, fs), n, skip=int(0.05 * fs))
    f = dsp.envelope_features(w_hp, fs, shaft).mean(0)
    names = dsp.FEATURE_NAMES[4:]
    assert f[names.index("bpfi_1x")] > 2.0 * f[names.index("bpfo_1x")]
