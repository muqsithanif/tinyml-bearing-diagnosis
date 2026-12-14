"""Turn recordings into labelled windows, keeping track of where each came from.

Every window carries its bearing code and recording id, so splits can be made
per bearing and leakage can be checked instead of assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config, dsp
from .data import list_recordings, load_vibration

TRANSIENT_SECONDS = 0.05  # dropped after the high-pass starts, per recording
WINDOWS_PER_RECORDING = 8  # first 8 windows (2.05 s) of each ~4 s recording; keeps the
                           # 64 kHz set within memory and gives every recording equal weight


@dataclass
class Windows:
    raw: np.ndarray        # (n, L) float32, signal at fs
    feat: np.ndarray       # (n, F) float32, physics features
    y: np.ndarray          # (n,) int class index
    bearing: np.ndarray    # (n,) str bearing code
    recording: np.ndarray  # (n,) str "<bearing>/<file stem>"
    setting: np.ndarray    # (n,) str operating setting
    fs: int

    def __len__(self):
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "Windows":
        return Windows(self.raw[mask], self.feat[mask], self.y[mask], self.bearing[mask],
                       self.recording[mask], self.setting[mask], self.fs)

    @staticmethod
    def concat(parts: list["Windows"]) -> "Windows":
        return Windows(*(np.concatenate([getattr(p, f) for p in parts]) for f in
                         ("raw", "feat", "y", "bearing", "recording", "setting")), fs=parts[0].fs)


def bearing_windows(bearing: str, fs: int, cache_dir: Path | None = None) -> Windows:
    cache = (cache_dir or config.CACHE_DIR) / f"windows_fs{fs}" / f"{bearing}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return Windows(z["raw"], z["feat"], z["y"], z["bearing"], z["recording"], z["setting"], fs)

    n = dsp.window_length(fs)
    skip = int(TRANSIENT_SECONDS * fs)
    label = config.label_of(bearing)
    parts = {k: [] for k in ("raw", "feat", "rec", "set")}
    for rec in list_recordings(bearing):
        x = dsp.resample(load_vibration(rec), fs)
        x_hp = dsp.highpass(x, fs)
        w = dsp.segment(x, n, skip)[:WINDOWS_PER_RECORDING]
        w_hp = dsp.segment(x_hp, n, skip)[:WINDOWS_PER_RECORDING]
        parts["raw"].append(w)
        parts["feat"].append(dsp.features(w, w_hp, fs, rec.speed_rpm / 60.0))
        parts["rec"] += [f"{bearing}/{rec.path.stem}"] * len(w)
        parts["set"] += [rec.setting] * len(w)
    raw = np.concatenate(parts["raw"]).astype(np.float32)
    out = Windows(raw, np.concatenate(parts["feat"]), np.full(len(raw), label),
                  np.array([bearing] * len(raw)), np.array(parts["rec"]), np.array(parts["set"]), fs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, raw=out.raw, feat=out.feat, y=out.y, bearing=out.bearing,
             recording=out.recording, setting=out.setting)
    return out


def load_split(protocol: str, fs: int) -> tuple[Windows, Windows]:
    p = config.PROTOCOLS[protocol]
    train = Windows.concat([bearing_windows(b, fs) for b in p["train"]])
    test = Windows.concat([bearing_windows(b, fs) for b in p["test"]])
    overlap = set(train.bearing) & set(test.bearing)
    assert not overlap, f"bearing leakage between train and test: {overlap}"
    return train, test
