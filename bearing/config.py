"""Dataset facts and evaluation protocols.

Every number here comes from Lessmeier et al. (2016), "Condition Monitoring of
Bearing Damage in Electromechanical Drive Systems by Using Motor Current
Signals of Electric Motors: A Benchmark Data Set for Data-Driven
Classification", PHM Society European Conference 3(1),
https://doi.org/10.36001/phme.2016.v3i1.1577 . Table numbers refer to that paper.
"""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("PADERBORN_ROOT", Path.home() / "data" / "paderborn"))
RAW_DIR = DATA_ROOT / "raw"      # official .rar archives
MAT_DIR = DATA_ROOT / "mat"      # extracted .mat files, one folder per bearing
CACHE_DIR = DATA_ROOT / "cache"  # float32 vibration arrays, one .npy per recording

FS_RAW = 64_000  # vibration sampling rate [Hz] (Section 3, measurement setup)

# Bearing 6203 geometry (Table 1).
N_BALLS = 8
BALL_DIAMETER_MM = 6.75
PITCH_DIAMETER_MM = 28.55
CONTACT_ANGLE_DEG = 0.0

# Operating settings (Table 6): name -> (speed rpm, load torque Nm, radial force N)
SETTINGS = {
    "N15_M07_F10": (1500, 0.7, 1000),
    "N09_M07_F10": (900, 0.7, 1000),
    "N15_M01_F10": (1500, 0.1, 1000),
    "N15_M07_F04": (1500, 0.7, 400),
}

CLASSES = ("healthy", "outer_race", "inner_race")

# Bearing codes by condition. K = healthy, KA = outer ring, KI = inner ring,
# KB = damage on both rings (excluded from the 3-class task).
HEALTHY = ("K001", "K002", "K003", "K004", "K005", "K006")
OR_ARTIFICIAL = ("KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09")
IR_ARTIFICIAL = ("KI01", "KI03", "KI05", "KI07", "KI08")
OR_REAL = ("KA04", "KA15", "KA16", "KA22", "KA30")          # Table 5
IR_REAL = ("KI04", "KI14", "KI16", "KI17", "KI18", "KI21")  # Table 5
COMBINED_REAL = ("KB23", "KB24", "KB27")


def label_of(bearing: str) -> int:
    if bearing.startswith("KA"):
        return CLASSES.index("outer_race")
    if bearing.startswith("KI"):
        return CLASSES.index("inner_race")
    if bearing.startswith("K0"):
        return CLASSES.index("healthy")
    raise ValueError(f"{bearing} has no 3-class label (combined damage)")


# Protocol "lessmeier": exactly Table 8 of the paper. Train on artificial
# damage, test on real damage, one healthy bearing on each side.
PROTOCOLS = {
    "lessmeier": {
        "train": ("K002", "KA01", "KA05", "KA07", "KI01", "KI05", "KI07"),
        "test": ("K001", "KA04", "KA15", "KA16", "KA22", "KA30",
                 "KI14", "KI16", "KI17", "KI18", "KI21"),
    },
    # Protocol "extended": same direction (artificial -> real) but with every
    # artificial bearing and three healthy bearings per side, so the healthy
    # class is not judged on a single bearing.
    "extended": {
        "train": ("K002", "K003", "K004") + OR_ARTIFICIAL + IR_ARTIFICIAL,
        "test": ("K001", "K005", "K006") + OR_REAL + IR_REAL,
    },
}


def characteristic_orders():
    """Bearing fault frequencies as multiples of shaft frequency.

    Standard kinematic formulas (Randall & Antoni, 2011, MSSP 25(2) 485-520).
    """
    import math
    r = BALL_DIAMETER_MM / PITCH_DIAMETER_MM * math.cos(math.radians(CONTACT_ANGLE_DEG))
    half_n = N_BALLS / 2
    return {
        "bpfo": half_n * (1 - r),  # ball pass frequency, outer race
        "bpfi": half_n * (1 + r),  # ball pass frequency, inner race
        "ftf": 0.5 * (1 - r),      # cage
        "bsf": PITCH_DIAMETER_MM / (2 * BALL_DIAMETER_MM) * (1 - r * r),  # ball spin
    }
