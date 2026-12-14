"""Load vibration recordings from the Paderborn .mat files.

Each bearing folder holds 80 recordings: 4 operating settings x 20 repetitions,
about 4 s each. Only the channel ``vibration_1`` (64 kHz) is used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config

_NAME = re.compile(r"^(N\d\d_M\d\d_F\d\d)_(K[A-Z]?\d\d+)_(\d+)\.(mat|npy)$")


@dataclass(frozen=True)
class Recording:
    bearing: str
    setting: str
    repetition: int
    path: Path

    @property
    def speed_rpm(self) -> float:
        return float(config.SETTINGS[self.setting][0])


def list_recordings(bearing: str, mat_dir: Path | None = None,
                    cache_dir: Path | None = None) -> list[Recording]:
    """Recordings of one bearing, from the extracted .mat files or, once those
    have been deleted by scripts/prepare_data.py, from the vibration cache."""
    folder = (mat_dir or config.MAT_DIR) / bearing
    files = sorted(folder.glob("*.mat"))
    if not files:
        folder = (cache_dir or config.CACHE_DIR) / bearing
        files = sorted(folder.glob("*.npy"))
    out = []
    for p in files:
        m = _NAME.match(p.name)
        if not m:
            continue
        setting, code, rep, _ = m.groups()
        if code != bearing:
            raise ValueError(f"{p} is filed under {bearing} but named {code}")
        out.append(Recording(bearing, setting, int(rep), p))
    if not out:
        raise FileNotFoundError(f"no recordings for {bearing} in {folder}")
    return out


def _read_mat(path: Path) -> np.ndarray:
    import scipy.io as sio

    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    key = [k for k in m if not k.startswith("__")][0]
    for ch in np.atleast_1d(m[key].Y):
        if ch.Name == "vibration_1":
            return np.asarray(ch.Data, dtype=np.float32)
    raise KeyError(f"vibration_1 not found in {path}")


def load_vibration(rec: Recording, cache_dir: Path | None = None) -> np.ndarray:
    """Vibration signal at 64 kHz as float32, cached as .npy after first read."""
    cache = (cache_dir or config.CACHE_DIR) / rec.bearing / (rec.path.stem + ".npy")
    if cache.exists():
        return np.load(cache)
    x = _read_mat(rec.path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, x)
    return x
