#!/usr/bin/env python3
"""
BorrowPHY — NVIDIA Sionna 5G NR PUSCH Neural Receiver Training & ONNX Export Pipeline.

Implements Research Blueprint 2 (§3.1):
- Defines a 2D ResNet-based neural receiver over stacked real/imaginary OFDM resource grids:
    Input  `iq_grid`: [Batch, 2 * N_rx, N_sym, N_sc]  (float32)
    Output `llrs`   : [Batch, N_sym, N_sc, bits_per_sym] (float32)
- Avoids complex-valued TensorFlow ops inside the exported inference graph so `tf2onnx`
  and TensorRT 10 (`trtexec --fp16`) compile cleanly with zero custom plugins.
- Exports `neural_rx.onnx`, prints the exact `trtexec` build command, and dumps binary
  little-endian float32 test vectors (`iq_input.bin`, `llr_expected.bin`) for BorrowPHY's
  automated Rust numerical parity verifier (`borrow-phy-core::parity`).

Usage:
  # On GPU / Google Colab+ with NVIDIA Sionna + TensorFlow + tf2onnx:
  python3 sionna_model/export_neural_rx.py --mode sionna --train-steps 200 --out-dir sionna_model/artifacts

  # On CPU-only dev machines without TensorFlow/Sionna (generates parity vectors for mock-gpu):
  python3 sionna_model/export_neural_rx.py --mode synthetic --out-dir sionna_model/test_vectors
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
from pathlib import Path
from typing import Tuple


PROFILES = {
    "compact": {
        "batch_size": 1,
        "num_rx_ant": 2,
        "num_ofdm_symbols": 14,
        "num_subcarriers": 72,
        "bits_per_symbol": 4,  # 16-QAM
    },
    "51rb": {
        "batch_size": 1,
        "num_rx_ant": 4,
        "num_ofdm_symbols": 14,
        "num_subcarriers": 612,
        "bits_per_symbol": 4,  # 16-QAM
    },
    "273rb": {
        "batch_size": 1,
        "num_rx_ant": 4,
        "num_ofdm_symbols": 14,
        "num_subcarriers": 3276,
        "bits_per_symbol": 6,  # 64-QAM
    },
}


def build_trtexec_command(
    onnx_path: Path,
    engine_path: Path,
    iq_dims: Tuple[int, int, int, int],
    dynamic_batch: bool,
    fp16: bool = True,
    int8: bool = False,
) -> str:
    b, c, h, w = iq_dims
    parts = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
    ]
    if fp16:
        parts.append("--fp16")
    if int8:
        parts.append("--int8")
    if dynamic_batch:
        parts.extend(
            [
                f"--minShapes=iq_grid:1x{c}x{h}x{w}",
                f"--optShapes=iq_grid:{b}x{c}x{h}x{w}",
                f"--maxShapes=iq_grid:{max(8, b)}x{c}x{h}x{w}",
            ]
        )
    parts.append("--memPoolSize=workspace:2048MiB")
    return " \\\n  ".join(parts)


def write_f32_bin(path: Path, values: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(values)}f", *values))


def run_synthetic_mode(cfg: dict, out_dir: Path, seed: int) -> None:
    """Pure-Python deterministic parity vector generator matching clasp-rx's mock-gpu backend."""
    rng = random.Random(seed)
    b = cfg["batch_size"]
    n_rx = cfg["num_rx_ant"]
    n_sym = cfg["num_ofdm_symbols"]
    n_sc = cfg["num_subcarriers"]
    bits = cfg["bits_per_symbol"]

    plane = n_sym * n_sc
    iq_len = b * (2 * n_rx) * plane
    llr_len = b * plane * bits

    iq = [rng.uniform(-1.2, 1.2) for _ in range(iq_len)]
    llrs = [0.0] * llr_len

    inv_n_rx = 1.0 / float(n_rx)
    batch_iq_stride = (2 * n_rx) * plane

    for bi in range(b):
        iq_base = bi * batch_iq_stride
        for s in range(n_sym):
            for sc in range(n_sc):
                grid_off = s * n_sc + sc
                re_acc = 0.0
                im_acc = 0.0
                for ant in range(n_rx):
                    re_acc += iq[iq_base + ant * plane + grid_off]
                    im_acc += iq[iq_base + (n_rx + ant) * plane + grid_off]
                re = re_acc * inv_n_rx
                im = im_acc * inv_n_rx

                out_base = ((bi * n_sym + s) * n_sc + sc) * bits
                if bits >= 1:
                    llrs[out_base] = 2.0 * re
                if bits >= 2:
                    llrs[out_base + 1] = 2.0 * im
                if bits >= 3:
                    llrs[out_base + 2] = 2.0 * (0.6324555 - abs(re))
                if bits >= 4:
                    llrs[out_base + 3] = 2.0 * (0.6324555 - abs(im))
                for k in range(4, bits):
                    phase = re if (k % 2 == 0) else im
                    llrs[out_base + k] = math.tanh(0.5 - abs(phase))

    iq_path = out_dir / "iq_input.bin"
    llr_path = out_dir / "llr_expected.bin"
    write_f32_bin(iq_path, iq)
    write_f32_bin(llr_path, llrs)

    iq_dims = (b, 2 * n_rx, n_sym, n_sc)
    llr_dims = (b, n_sym, n_sc, bits)
    trtexec_cmd = build_trtexec_command(
        out_dir / "neural_rx.onnx",
        out_dir / "neural_rx_fp16.engine",
        iq_dims=iq_dims,
        dynamic_batch=False,
    )

    meta = {
        "mode": "synthetic",
        "iq_tensor_name": "iq_grid",
        "llr_tensor_name": "llrs",
        "iq_dims": list(iq_dims),
        "llr_dims": list(llr_dims),
        "dtype": "f32",
        "trtexec_command": trtexec_cmd,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"[BorrowPHY] Wrote synthetic parity vectors to {out_dir}")
    print(f"  iq_input.bin     : {len(iq)} float32s ({iq_path.stat().st_size} bytes)")
    print(f"  llr_expected.bin : {len(llrs)} float32s ({llr_path.stat().st_size} bytes)")
    print(f"  metadata.json    : {meta_path}")


def build_keras_resnet(
    in_ch: int,
    n_sym: int,
    n_sc: int,
    bits: int,
    batch_size: int | None,
    num_res_blocks: int,
    channels: int,
    fp16_io: bool = False,
):
    import tensorflow as tf

    io_dtype = tf.float16 if fp16_io else tf.float32
    conv_dtype = "mixed_float16" if fp16_io else "float32"

    iq_input = tf.keras.Input(
        shape=(in_ch, n_sym, n_sc),
        batch_size=batch_size,
        dtype=io_dtype,
        name="iq_grid",
    )
    x = tf.keras.layers.Permute((2, 3, 1), dtype=conv_dtype, name="nchw_to_nhwc")(iq_input)
    x = tf.keras.layers.Conv2D(
        channels, kernel_size=3, padding="same", dtype=conv_dtype, name="stem_conv"
    )(x)
    x = tf.keras.layers.LayerNormalization(dtype=conv_dtype, name="stem_ln")(x)
    x = tf.keras.layers.ReLU(dtype=conv_dtype, name="stem_relu")(x)

    for idx in range(num_res_blocks):
        residual = x
        x = tf.keras.layers.LayerNormalization(dtype=conv_dtype, name=f"res{idx}_ln1")(x)
        x = tf.keras.layers.ReLU(dtype=conv_dtype, name=f"res{idx}_relu1")(x)
        x = tf.keras.layers.Conv2D(
            channels,
            kernel_size=3,
            padding="same",
            dilation_rate=(1, 1),
            dtype=conv_dtype,
            name=f"res{idx}_conv1",
        )(x)
        x = tf.keras.layers.LayerNormalization(dtype=conv_dtype, name=f"res{idx}_ln2")(x)
        x = tf.keras.layers.ReLU(dtype=conv_dtype, name=f"res{idx}_relu2")(x)
        x = tf.keras.layers.Conv2D(
            channels,
            kernel_size=3,
            padding="same",
            dilation_rate=(1, 2),
            dtype=conv_dtype,
            name=f"res{idx}_conv2",
        )(x)
        x = tf.keras.layers.Add(dtype=conv_dtype, name=f"res{idx}_add")([residual, x])

    llrs_out = tf.keras.layers.Conv2D(
        bits, kernel_size=1, padding="same", activation=None, dtype=conv_dtype, name="llrs"
    )(x)
    if fp16_io:
        llrs_out = tf.keras.layers.Activation("linear", dtype="float16", name="llrs_fp16")(llrs_out)

    return tf.keras.Model(
        inputs=iq_input,
        outputs=llrs_out,
        name="SionnaPuschNeuralRxFP16" if fp16_io else "SionnaPuschNeuralRx",
    )


def export_model_to_onnx(model, onnx_path: Path, input_spec, tf, tf2onnx) -> None:
    @tf.function(input_signature=input_spec)
    def serving_fn(iq_grid):
        return {"llrs": model(iq_grid, training=False)}

    model_proto, _ = tf2onnx.convert.from_function(
        serving_fn,
        input_signature=input_spec,
        opset=17,
        output_path=str(onnx_path),
    )
    init_names = {init.name for init in model_proto.graph.initializer}
    user_inputs = [t for t in model_proto.graph.input if t.name not in init_names]
    if user_inputs and user_inputs[0].name != "iq_grid":
        old_in = user_inputs[0].name
        for node in model_proto.graph.node:
            for i, x_name in enumerate(node.input):
                if x_name == old_in:
                    node.input[i] = "iq_grid"
        user_inputs[0].name = "iq_grid"

    if model_proto.graph.output and model_proto.graph.output[0].name != "llrs":
        old_out = model_proto.graph.output[0].name
        for node in model_proto.graph.node:
            for i, o in enumerate(node.output):
                if o == old_out:
                    node.output[i] = "llrs"
        model_proto.graph.output[0].name = "llrs"

    with open(onnx_path, "wb") as f:
        f.write(model_proto.SerializeToString())

    try:
        import onnx

        onnx.checker.check_model(str(onnx_path))
        print(f"[BorrowPHY] onnx.checker.check_model PASSED: {onnx_path}")
    except Exception as exc:
        print(f"[BorrowPHY] warning: onnx.checker reported: {exc}")


def run_sionna_mode(
    cfg: dict,
    out_dir: Path,
    train_steps: int,
    num_res_blocks: int,
    channels: int,
    dynamic_batch: bool,
    export_fp16: bool,
    seed: int,
) -> None:
    """Full NVIDIA Sionna + TensorFlow/Keras ResNet-2D neural receiver export to ONNX."""
    import numpy as np
    import tensorflow as tf
    import tf2onnx

    try:
        import sionna  # noqa: F401

        has_sionna = True
    except ImportError:
        has_sionna = False

    tf.random.set_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    b = cfg["batch_size"]
    n_rx = cfg["num_rx_ant"]
    n_sym = cfg["num_ofdm_symbols"]
    n_sc = cfg["num_subcarriers"]
    bits = cfg["bits_per_symbol"]
    in_ch = 2 * n_rx

    model = build_keras_resnet(
        in_ch=in_ch,
        n_sym=n_sym,
        n_sc=n_sc,
        bits=bits,
        batch_size=None if dynamic_batch else b,
        num_res_blocks=num_res_blocks,
        channels=channels,
        fp16_io=False,
    )
    model.summary()

    if train_steps > 0:
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        train_batch = 16
        print(f"[BorrowPHY] Running {train_steps} training steps (sionna_installed={has_sionna})...")
        for step in range(train_steps):
            tx_bits = np.random.randint(0, 2, size=(train_batch, n_sym, n_sc, bits)).astype(np.float32)
            re = (2.0 * tx_bits[..., 0] - 1.0) * (3.0 - 2.0 * tx_bits[..., 2]) / math.sqrt(10.0)
            im = (2.0 * tx_bits[..., 1] - 1.0) * (3.0 - 2.0 * tx_bits[..., 3]) / math.sqrt(10.0)
            noise_std = 0.15
            iq_batch = np.zeros((train_batch, in_ch, n_sym, n_sc), dtype=np.float32)
            for ant in range(n_rx):
                iq_batch[:, ant, :, :] = re + np.random.normal(0.0, noise_std, size=re.shape)
                iq_batch[:, n_rx + ant, :, :] = im + np.random.normal(0.0, noise_std, size=im.shape)

            with tf.GradientTape() as tape:
                pred_llrs = model(iq_batch, training=True)
                loss = loss_fn(tx_bits, pred_llrs)
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            if (step + 1) % max(1, train_steps // 5) == 0:
                print(f"  step {step + 1}/{train_steps} | BCE loss = {float(loss):.4f}")

    # 1. Export FP32 ONNX
    onnx_path = out_dir / "neural_rx.onnx"
    spec_f32 = (
        tf.TensorSpec(
            (None if dynamic_batch else b, in_ch, n_sym, n_sc),
            tf.float32,
            name="iq_grid",
        ),
    )
    export_model_to_onnx(model, onnx_path, spec_f32, tf, tf2onnx)

    # 2. Optional strongly-typed FP16 ONNX (mixed_float16 Conv2D + FP16 I/O tensors)
    onnx_fp16_path = None
    if export_fp16:
        model_fp16 = build_keras_resnet(
            in_ch=in_ch,
            n_sym=n_sym,
            n_sc=n_sc,
            bits=bits,
            batch_size=None if dynamic_batch else b,
            num_res_blocks=num_res_blocks,
            channels=channels,
            fp16_io=True,
        )
        model_fp16.set_weights(model.get_weights())
        onnx_fp16_path = out_dir / "neural_rx_fp16.onnx"
        spec_f16 = (
            tf.TensorSpec(
                (None if dynamic_batch else b, in_ch, n_sym, n_sc),
                tf.float16,
                name="iq_grid",
            ),
        )
        export_model_to_onnx(model_fp16, onnx_fp16_path, spec_f16, tf, tf2onnx)

    # Generate ground-truth binary parity vectors (FP32 reference)
    test_iq = np.random.normal(0.0, 0.7, size=(b, in_ch, n_sym, n_sc)).astype(np.float32)
    test_llrs = model(test_iq, training=False).numpy().astype(np.float32)

    iq_path = out_dir / "iq_input.bin"
    llr_path = out_dir / "llr_expected.bin"
    test_iq.tofile(iq_path)
    test_llrs.tofile(llr_path)

    iq_dims = (b, in_ch, n_sym, n_sc)
    llr_dims = (b, n_sym, n_sc, bits)
    trtexec_cmd = build_trtexec_command(
        onnx_path=onnx_fp16_path or onnx_path,
        engine_path=out_dir / "neural_rx_fp16.engine",
        iq_dims=iq_dims,
        dynamic_batch=dynamic_batch,
    )

    meta = {
        "mode": "sionna",
        "iq_tensor_name": "iq_grid",
        "llr_tensor_name": "llrs",
        "iq_dims": list(iq_dims),
        "llr_dims": list(llr_dims),
        "dtype": "f16" if export_fp16 else "f32",
        "onnx_path": str(onnx_path),
        "onnx_fp16_path": str(onnx_fp16_path) if onnx_fp16_path else None,
        "trtexec_command": trtexec_cmd,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"\n[BorrowPHY] Exported ONNX model to {onnx_path}")
    if onnx_fp16_path:
        print(f"[BorrowPHY] Exported strongly-typed FP16 ONNX to {onnx_fp16_path}")
        print(f"  Build TRT 11 strongly-typed FP16 engine:")
        print(f"  trtexec --onnx={onnx_fp16_path} --saveEngine={out_dir / 'neural_rx_fp16.engine'} --stronglyTyped")
    print(f"[BorrowPHY] Wrote ground-truth vectors: {iq_path}, {llr_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BorrowPHY Sionna Neural Receiver Exporter")
    parser.add_argument(
        "--mode",
        choices=["sionna", "synthetic"],
        default="sionna",
        help="sionna = TensorFlow/Sionna ONNX export; synthetic = pure-Python parity vectors for mock-gpu",
    )
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="compact")
    parser.add_argument("--out-dir", type=Path, default=Path("sionna_model/test_vectors"))
    parser.add_argument("--train-steps", type=int, default=50)
    parser.add_argument("--res-blocks", type=int, default=4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--dynamic-batch", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="Also export strongly-typed FP16 ONNX (neural_rx_fp16.onnx)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    cfg = PROFILES[args.profile]
    if args.mode == "synthetic":
        run_synthetic_mode(cfg, args.out_dir, args.seed)
    else:
        run_sionna_mode(
            cfg,
            out_dir=args.out_dir,
            train_steps=args.train_steps,
            num_res_blocks=args.res_blocks,
            channels=args.channels,
            dynamic_batch=args.dynamic_batch,
            export_fp16=args.fp16,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
