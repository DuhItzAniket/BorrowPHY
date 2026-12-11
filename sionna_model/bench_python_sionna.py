#!/usr/bin/env python3
"""
BorrowPHY — Baseline (1): Native Python + NVIDIA Sionna / TensorFlow Inference Benchmark.

Provides an apples-to-apples GPU benchmark of:
  - `python-eager` : Native TensorFlow/Sionna eager execution (host->GPU->host per slot)
  - `python-graph` : Compiled `@tf.function` graph execution (host->GPU->host per slot)

Uses the exact same ResNet-2D 5G NR PUSCH neural receiver architecture, OFDM grid profiles
(`compact`, `51rb`, `273rb`), warmup/measurement protocol, and unified CSV schema as
`borrow-phy-bench` (Safe Rust) and `baseline_rx_cuda` (C++17 TensorRT).
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

PROFILES = {
    "compact": (1, 2, 14, 72, 4),
    "51rb": (1, 4, 14, 612, 4),
    "273rb": (1, 4, 14, 3276, 6),
}


def build_resnet_rx(n_rx: int, n_sym: int, n_sc: int, bits: int, num_res_blocks: int = 4, channels: int = 64):
    import tensorflow as tf

    in_ch = 2 * n_rx
    iq_input = tf.keras.Input(shape=(in_ch, n_sym, n_sc), batch_size=1, dtype=tf.float32, name="iq_grid")
    x = tf.keras.layers.Permute((2, 3, 1), name="nchw_to_nhwc")(iq_input)
    x = tf.keras.layers.Conv2D(channels, kernel_size=3, padding="same", name="stem_conv")(x)
    x = tf.keras.layers.LayerNormalization(name="stem_ln")(x)
    x = tf.keras.layers.ReLU(name="stem_relu")(x)

    for idx in range(num_res_blocks):
        residual = x
        x = tf.keras.layers.LayerNormalization(name=f"res{idx}_ln1")(x)
        x = tf.keras.layers.ReLU(name=f"res{idx}_relu1")(x)
        x = tf.keras.layers.Conv2D(channels, kernel_size=3, padding="same", dilation_rate=(1, 1), name=f"res{idx}_conv1")(x)
        x = tf.keras.layers.LayerNormalization(name=f"res{idx}_ln2")(x)
        x = tf.keras.layers.ReLU(name=f"res{idx}_relu2")(x)
        x = tf.keras.layers.Conv2D(channels, kernel_size=3, padding="same", dilation_rate=(1, 2), name=f"res{idx}_conv2")(x)
        x = tf.keras.layers.Add(name=f"res{idx}_add")([residual, x])

    llrs_out = tf.keras.layers.Conv2D(bits, kernel_size=1, padding="same", activation=None, name="llrs")(x)
    return tf.keras.Model(inputs=iq_input, outputs=llrs_out, name="SionnaPuschNeuralRx")


def run_benchmark(
    runtime_name: str,
    fn,
    iq_host,
    warmup: int,
    slots: int,
    llr_len: int,
    numerology: int,
    profile: str,
    csv_path: Path | None,
) -> None:
    import tensorflow as tf

    slot_budget_us = 250 if numerology == 2 else 500

    # Warmup
    for _ in range(warmup):
        out = fn(tf.convert_to_tensor(iq_host))
        _ = out.numpy()

    latencies_ns: list[int] = []
    wall_start = time.perf_counter_ns()
    for _ in range(slots):
        t0 = time.perf_counter_ns()
        out = fn(tf.convert_to_tensor(iq_host))
        _ = out.numpy()  # Force full D2H sync matching Rust/C++ end-to-end slot contract
        latencies_ns.append(time.perf_counter_ns() - t0)
    wall_sec = (time.perf_counter_ns() - wall_start) / 1e9

    latencies_ns.sort()

    def at_q(q: float) -> float:
        idx = min(len(latencies_ns) - 1, math.ceil(q * (len(latencies_ns) - 1)))
        return latencies_ns[idx] / 1_000.0

    min_us = latencies_ns[0] / 1_000.0
    mean_us = (sum(latencies_ns) / len(latencies_ns)) / 1_000.0
    p50_us = at_q(0.50)
    p90_us = at_q(0.90)
    p99_us = at_q(0.99)
    p999_us = at_q(0.999)
    max_us = latencies_ns[-1] / 1_000.0
    jitter_us = p999_us - p50_us
    slots_per_sec = slots / wall_sec
    mbps = (slots_per_sec * llr_len) / 1e6
    over_budget = sum(1 for v in latencies_ns if v > slot_budget_us * 1_000)
    miss_pct = 100.0 * over_budget / slots

    print(f"=== Python Sionna Baseline ({runtime_name}) ===")
    print(f"  Profile            : {profile}")
    print(f"  Measured slots     : {slots}")
    print(f"  Throughput         : {slots_per_sec:.1f} slots/sec | {mbps:.2f} Mbps (coded LLR)")
    print(f"  Latency (us)       : Min={min_us:.2f} | Mean={mean_us:.2f} | P50={p50_us:.2f} | P90={p90_us:.2f} | P99={p99_us:.2f} | P99.9={p999_us:.2f} | Max={max_us:.2f}")
    print(f"  Tail jitter (us)   : {jitter_us:.2f} (P99.9 - P50)")
    print(f"  Deadline misses    : {over_budget} ({miss_pct:.3f}%)")

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow([
                    "runtime", "backend", "profile", "streams", "slots", "numerology",
                    "slots_per_sec", "mbps", "min_us", "mean_us", "p50_us", "p90_us",
                    "p99_us", "p999_us", "max_us", "jitter_us", "deadline_miss_pct", "drop_rate_pct",
                ])
            w.writerow([
                runtime_name, "tf-sionna", profile, 1, slots, numerology,
                f"{slots_per_sec:.2f}", f"{mbps:.2f}", f"{min_us:.3f}", f"{mean_us:.3f}",
                f"{p50_us:.3f}", f"{p90_us:.3f}", f"{p99_us:.3f}", f"{p999_us:.3f}",
                f"{max_us:.3f}", f"{jitter_us:.3f}", f"{miss_pct:.4f}", "0.0000",
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Native Python + Sionna/TF Eager & Graph Modes")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="compact")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--eager-slots", type=int, default=500)
    parser.add_argument("--graph-slots", type=int, default=2000)
    parser.add_argument("--numerology", type=int, choices=[1, 2], default=2)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    import numpy as np
    import tensorflow as tf

    b, n_rx, n_sym, n_sc, bits = PROFILES[args.profile]
    llr_len = b * n_sym * n_sc * bits
    model = build_resnet_rx(n_rx, n_sym, n_sc, bits)
    iq_host = np.random.normal(0.0, 0.7, size=(b, 2 * n_rx, n_sym, n_sc)).astype(np.float32)

    # 1. Native Python Eager execution
    run_benchmark(
        "python-eager",
        lambda x: model(x, training=False),
        iq_host,
        args.warmup,
        args.eager_slots,
        llr_len,
        args.numerology,
        args.profile,
        args.csv,
    )

    # 2. Compiled @tf.function Graph execution
    @tf.function(input_signature=[tf.TensorSpec((b, 2 * n_rx, n_sym, n_sc), tf.float32)])
    def graph_infer(x):
        return model(x, training=False)

    run_benchmark(
        "python-graph",
        graph_infer,
        iq_host,
        args.warmup,
        args.graph_slots,
        llr_len,
        args.numerology,
        args.profile,
        args.csv,
    )


if __name__ == "__main__":
    main()
