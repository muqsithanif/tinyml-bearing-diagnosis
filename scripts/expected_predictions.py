"""PC reference for the on-device equivalence test.

Runs the exported int8 model with the TFLite interpreter on exactly the windows the
virtual sensor will replay (same plan, same seed) and writes, per window id, the
true class and the PC prediction. tests/system compares the node's MQTT output with it.

    python scripts/expected_predictions.py --bearings K001,KA04,KI18 --recordings 2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from bearing import config, dsp, models  # noqa: E402
from bearing.dataset import TRANSIENT_SECONDS, WINDOWS_PER_RECORDING  # noqa: E402
from bearing.data import load_vibration  # noqa: E402
from train import run_tflite  # noqa: E402
from virtual_sensor import plan  # noqa: E402


def model_meta():
    cfg = (ROOT / "firmware" / "main" / "model_config.h").read_text()
    name = cfg.split('#define MODEL_NAME "')[1].split('"')[0]
    return ROOT / "artifacts" / name, name


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bearings")
    g.add_argument("--protocol", choices=list(config.PROTOCOLS))
    ap.add_argument("--recordings", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "system" / "expected.json")
    args = ap.parse_args()

    art, name = model_meta()
    model_name, fs = name.split("_", 1)[1].rsplit("_fs", 1)
    fs = int(fs)
    blob = (art / "model_int8.tflite").read_bytes()
    sc = np.load(art / "scaler.npz")
    scaler = models.FeatureScaler()
    scaler.mean, scaler.std = sc["mean"], sc["std"]

    bearings = args.bearings.split(",") if args.bearings else list(config.PROTOCOLS[args.protocol]["test"])
    n, skip = dsp.window_length(fs), int(TRANSIENT_SECONDS * fs)
    raw, feat, labels = [], [], []
    for rec in plan(bearings, args.recordings):
        x = dsp.resample(load_vibration(rec), fs)
        w = dsp.segment(x, n, skip)[:WINDOWS_PER_RECORDING]
        w_hp = dsp.segment(dsp.highpass(x, fs), n, skip)[:WINDOWS_PER_RECORDING]
        raw.append(w)
        feat.append(dsp.features(w, w_hp, fs, rec.speed_rpm / 60))
        labels += [config.label_of(rec.bearing)] * len(w)
    raw, feat = np.concatenate(raw), np.concatenate(feat)
    x = scaler.transform(feat) if model_name == "feature_mlp" else models.standardize_windows(raw)[..., None]
    proba = run_tflite(blob, x)
    out = {"model": name, "windows": [
        {"win": i, "label": int(labels[i]), "pc_cls": int(proba[i].argmax()), "pc_p": [round(float(v), 4) for v in proba[i]]}
        for i in range(len(proba))]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    acc = float(np.mean(proba.argmax(1) == np.array(labels)))
    print(f"{len(proba)} windows, PC int8 window accuracy {acc:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
