"""The two model families compared in research question P2.

* ``feature_mlp``: physics features (dsp.features) -> small dense network.
* ``raw_cnn``: 1-D CNN on the standardized raw window. The first layer uses a
  wide kernel with a large stride, following WDCNN (Zhang et al., 2017,
  Sensors 17(2), 425), then shrunk to fit a microcontroller. Kernel and stride
  scale with the sampling rate so the first layer always covers the same time
  span.

Both are plain Keras models made only of operators that TensorFlow Lite Micro
supports with int8 kernels (Conv2D-as-Conv1D, MaxPool, Mean, FullyConnected,
Softmax).
"""
from __future__ import annotations

import numpy as np


def _tf():
    import tensorflow as tf
    return tf


def feature_mlp(n_features: int, n_classes: int = 3, hidden: int = 16):
    tf = _tf()
    inp = tf.keras.Input((n_features,), name="features")
    x = tf.keras.layers.Dense(hidden, activation="relu")(inp)
    x = tf.keras.layers.Dense(hidden, activation="relu")(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="feature_mlp")


def raw_cnn(window_len: int, fs: int, n_classes: int = 3, width: int = 16):
    """Wide first kernel spans 4 ms; stride 1 ms."""
    tf = _tf()
    L = tf.keras.layers
    k1 = max(8, int(round(0.004 * fs)))
    s1 = max(2, int(round(0.001 * fs)))
    inp = tf.keras.Input((window_len, 1), name="signal")
    x = L.Conv1D(width, k1, strides=s1, padding="same", use_bias=False)(inp)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = L.MaxPool1D(2)(x)
    for f in (width, 2 * width, 2 * width):
        x = L.Conv1D(f, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPool1D(2)(x)
    x = L.GlobalAveragePooling1D()(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="raw_cnn")


def standardize_windows(w: np.ndarray) -> np.ndarray:
    """Per-window z-score: removes sensor gain and offset, cheap on device."""
    mu = w.mean(axis=-1, keepdims=True)
    sd = w.std(axis=-1, keepdims=True)
    return ((w - mu) / np.maximum(sd, 1e-12)).astype(np.float32)


class FeatureScaler:
    """Mean/std fitted on training windows only; exported to firmware as constants."""

    def fit(self, x: np.ndarray) -> "FeatureScaler":
        self.mean = x.mean(axis=0).astype(np.float32)
        self.std = np.maximum(x.std(axis=0), 1e-6).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)
