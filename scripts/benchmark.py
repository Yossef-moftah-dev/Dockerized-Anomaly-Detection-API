"""Benchmark genuine model inference on CPU; requires an externally supplied checkpoint."""

from __future__ import annotations

import os
import platform
import statistics
import time

import numpy as np
import tensorflow as tf


MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/casting_product_detection.hdf5")
WARMUP = int(os.getenv("BENCHMARK_WARMUP", "5"))
SAMPLES = int(os.getenv("BENCHMARK_SAMPLES", "50"))


def main() -> None:
    if not os.path.isfile(MODEL_PATH):
        raise SystemExit("Missing real model artifact: " + MODEL_PATH)

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if tuple(model.input_shape) != (None, 300, 300, 1):
        raise SystemExit("Benchmark model input shape is incompatible.")
    if tuple(model.output_shape) != (None, 1):
        raise SystemExit("Benchmark model output shape is incompatible.")

    image = np.zeros((1, 300, 300, 1), dtype=np.float32)
    for _ in range(WARMUP):
        model.predict(image, verbose=0)

    timings = []
    for _ in range(SAMPLES):
        started = time.perf_counter()
        output = np.asarray(model.predict(image, verbose=0), dtype=np.float64)
        timings.append((time.perf_counter() - started) * 1000.0)
        if output.shape != (1, 1) or not np.isfinite(output).all():
            raise SystemExit("Benchmark model produced an invalid result.")
        if np.any((output < 0.0) | (output > 1.0)):
            raise SystemExit("Benchmark model probability is outside [0, 1].")

    timings.sort()
    p95_index = min(len(timings) - 1, int(round(0.95 * (len(timings) - 1))))
    print("hardware:", platform.processor() or "unknown")
    print("logical_cpu_count:", os.cpu_count())
    print("python:", platform.python_version())
    print("tensorflow:", tf.__version__)
    print("warmup_calls:", WARMUP)
    print("sample_calls:", SAMPLES)
    print("median_ms:", round(statistics.median(timings), 3))
    print("p95_ms:", round(timings[p95_index], 3))


if __name__ == "__main__":
    main()
