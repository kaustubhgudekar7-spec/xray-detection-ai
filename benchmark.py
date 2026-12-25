"""Measure latency before and after optimisation:  python benchmark.py --task pneumonia"""
import argparse
import time

import numpy as np
import tensorflow as tf

from config import DATA_DIR, MODEL_DIR, TASKS
from inference import make_predictor
from preprocess import preprocess_bytes


def measure(fn, images):
    for raw in images[:3]:          # warm-up
        fn(raw)
    times, outputs = [], []
    for raw in images:
        start = time.perf_counter()
        outputs.append(fn(raw))
        times.append((time.perf_counter() - start) * 1000)
    return np.median(times), np.array(outputs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()

    model = tf.keras.models.load_model(MODEL_DIR / f"{args.task}.keras")
    files = sorted(p for p in (DATA_DIR / args.task / "test").rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit("No test images found.")
    picks = np.random.default_rng(0).choice(len(files), min(args.n, len(files)), replace=False)
    images = [files[i].read_bytes() for i in picks]

    def baseline(raw):
        return float(model.predict(preprocess_bytes(raw)[tf.newaxis], verbose=0)[0, 0])

    base_ms, base_out = measure(baseline, images)
    fast_ms, fast_out = measure(make_predictor(model), images)

    print(f"Images timed:          {len(images)}")
    print(f"Baseline (predict):    {base_ms:.1f} ms median")
    print(f"Optimised (compiled):  {fast_ms:.1f} ms median")
    print(f"Latency reduction:     {100 * (1 - fast_ms / base_ms):.1f}%")
    print(f"Max output difference: {np.abs(base_out - fast_out).max():.2e}")


if __name__ == "__main__":
    main()
