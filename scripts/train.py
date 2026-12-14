"""Train, evaluate and quantize one configuration over several seeds.

    python scripts/train.py --protocol lessmeier --model feature_mlp --fs 64000

Protocols
  lessmeier, extended   train on artificial damage, test on real damage, split by bearing
  random                the common leaky practice: windows of all bearings pooled and
                        split at random; reported only to measure the leakage effect

Hyperparameters are fixed before any test result is seen; nothing is tuned on the
test bearings and there is no early stopping on them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from bearing import config, metrics, models  # noqa: E402
from bearing.dataset import Windows, bearing_windows, load_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = {"feature_mlp": 150, "raw_cnn": 30}
BATCH = 64
LR = 1e-3


def random_split(fs: int, seed: int) -> tuple[Windows, Windows]:
    from sklearn.model_selection import train_test_split
    p = config.PROTOCOLS["extended"]
    allw = Windows.concat([bearing_windows(b, fs) for b in p["train"] + p["test"]])
    idx = np.arange(len(allw))
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=allw.y)
    return allw.subset(tr), allw.subset(te)


def inputs(model_name: str, w: Windows, scaler=None):
    if model_name == "feature_mlp":
        return scaler.transform(w.feat)
    return models.standardize_windows(w.raw)[..., None]


def build(model_name: str, w: Windows):
    if model_name == "feature_mlp":
        return models.feature_mlp(w.feat.shape[1])
    return models.raw_cnn(w.raw.shape[1], w.fs)


def class_weights(y):
    counts = np.bincount(y, minlength=len(config.CLASSES))
    return {i: len(y) / (len(counts) * c) for i, c in enumerate(counts) if c}


def quantize(model, rep: np.ndarray) -> bytes:
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([r[None]] for r in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def run_tflite(blob: bytes, x: np.ndarray) -> np.ndarray:
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = i["quantization"]
    so, zo = o["quantization"]
    out = np.empty((len(x), o["shape"][-1]), np.float32)
    for k in range(len(x)):
        q = np.clip(np.round(x[k] / si + zi), -128, 127).astype(np.int8)
        it.set_tensor(i["index"], q[None])
        it.invoke()
        out[k] = (it.get_tensor(o["index"])[0].astype(np.float32) - zo) * so
    return out


def evaluate(proba, w: Windows) -> dict:
    pred = proba.argmax(1)
    s = metrics.scores(w.y, pred)
    s["accuracy"] = float((pred == w.y).mean())
    s["per_bearing_accuracy"] = metrics.per_bearing_accuracy(w.y, pred, w.bearing)
    # per operating setting; N15_M07_F10 is the setting Lessmeier et al. (2016, Table 9) report
    s["per_setting_accuracy"] = {st: float((pred[w.setting == st] == w.y[w.setting == st]).mean())
                                 for st in np.unique(w.setting)}
    recs, rec_pred = metrics.recording_vote(pred, proba, w.recording)
    rec_true = np.array([w.y[w.recording == r][0] for r in recs])
    s["recording_macro_f1"] = metrics.scores(rec_true, rec_pred)["macro_f1"]
    if len(np.unique(w.bearing)) > 3:
        s["macro_f1_ci95_over_bearings"] = metrics.bootstrap_over_bearings(w.y, pred, w.bearing)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["lessmeier", "extended", "random"], required=True)
    ap.add_argument("--model", choices=["feature_mlp", "raw_cnn"], required=True)
    ap.add_argument("--fs", type=int, default=64000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no-quant", action="store_true")
    args = ap.parse_args()

    import tensorflow as tf
    tag = f"{args.protocol}_{args.model}_fs{args.fs}"
    out_dir = ROOT / "results" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = ROOT / "artifacts" / tag
    runs = []
    for seed in range(args.seeds):
        t0 = time.time()
        tf.keras.utils.set_random_seed(seed)
        if args.protocol == "random":
            train, test = random_split(args.fs, seed)
        else:
            train, test = load_split(args.protocol, args.fs)
        scaler = models.FeatureScaler().fit(train.feat)
        xtr, xte = inputs(args.model, train, scaler), inputs(args.model, test, scaler)
        model = build(args.model, train)
        model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(xtr, train.y, epochs=EPOCHS[args.model], batch_size=BATCH, verbose=0,
                  class_weight=class_weights(train.y), shuffle=True)
        proba = model.predict(xte, batch_size=256, verbose=0)
        run = {"seed": seed, "n_train": len(train), "n_test": len(test),
               "train_bearings": sorted(set(train.bearing)), "test_bearings": sorted(set(test.bearing)),
               "float": evaluate(proba, test), "params": int(model.count_params())}
        if not args.no_quant:
            rng = np.random.default_rng(seed)
            rep = xtr[rng.choice(len(xtr), min(300, len(xtr)), replace=False)]
            blob = quantize(model, rep)
            run["int8"] = evaluate(run_tflite(blob, xte), test)
            run["tflite_bytes"] = len(blob)
            if seed == 0:
                art_dir.mkdir(parents=True, exist_ok=True)
                (art_dir / "model_int8.tflite").write_bytes(blob)
                model.save(art_dir / "model.keras")
                np.savez(art_dir / "scaler.npz", mean=scaler.mean, std=scaler.std)
        run["seconds"] = round(time.time() - t0, 1)
        runs.append(run)
        q = f" int8 {run['int8']['macro_f1']:.3f}" if "int8" in run else ""
        print(f"{tag} seed {seed}: macro-F1 {run['float']['macro_f1']:.3f}{q} ({run['seconds']} s)", flush=True)

    f1 = np.array([r["float"]["macro_f1"] for r in runs])
    summary = {"tag": tag, "protocol": args.protocol, "model": args.model, "fs": args.fs,
               "macro_f1_mean": float(f1.mean()), "macro_f1_std": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
               "runs": runs}
    if not args.no_quant:
        q = np.array([r["int8"]["macro_f1"] for r in runs])
        summary.update(int8_macro_f1_mean=float(q.mean()), int8_drop_mean=float((f1 - q).mean()))
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1))
    print(f"{tag}: macro-F1 {f1.mean():.3f} +/- {summary['macro_f1_std']:.3f}")


if __name__ == "__main__":
    main()
