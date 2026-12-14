"""Simulated bearing vibration with known fault frequencies (for tests only).

Model after Randall & Antoni (2011): impacts at the fault rate, each exciting a
decaying structural resonance; inner-race impacts are amplitude-modulated at shaft
speed because the defect rotates through the load zone. Plus white noise.
"""
import numpy as np

from . import config


def bearing_signal(fs, shaft_hz, fault="outer", seconds=1.0, resonance_hz=None, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    resonance_hz = resonance_hz or min(3000.0, 0.35 * fs)
    t = np.arange(int(seconds * fs)) / fs
    x = noise * rng.standard_normal(len(t))
    if fault == "none":
        return x.astype(np.float32)
    order = config.characteristic_orders()["bpfo" if fault == "outer" else "bpfi"]
    rate = order * shaft_hz
    tau = np.arange(int(0.004 * fs)) / fs
    ring = np.exp(-tau * 800) * np.sin(2 * np.pi * resonance_hz * tau)
    for t0 in np.arange(0, seconds, 1 / rate):
        amp = 1.0 if fault == "outer" else 0.6 + 0.4 * np.cos(2 * np.pi * shaft_hz * t0)
        i = int(t0 * fs)
        seg = ring[: len(x) - i]
        x[i:i + len(seg)] += amp * seg
    return x.astype(np.float32)
