#!/usr/bin/env python3
"""
BorrowPHY — Upgrade B: Real 3GPP TR 38.901 CDL-C + 5G NR LDPC Coded BLER Evaluation.

Trains a 2D ResNet 5G NR PUSCH Neural Receiver directly on 3GPP CDL-C high-mobility fading
channels using NVIDIA Sionna, exports both FP32 and strongly-typed FP16 ONNX graphs,
compiles the TensorRT 11.5 FP16 engine, and evaluates coded BLER & uncoded BER across
Eb/N0 = -2 dB .. +14 dB for three receivers:
  1. Classical 5G NR Baseline: LS Channel Estimation + LMMSE Equalization + APP Demapper + LDPC5GDecoder
  2. Sionna FP32 Neural Receiver + LDPC5GDecoder
  3. BorrowPHY TensorRT FP16 Strongly-Typed Engine + LDPC5GDecoder

Also exports the trained CDL-C FP16 engine + parity vectors (`iq_input.bin`, `llr_expected.bin`)
for direct execution in BorrowPHY Rust (`--dtype f16 --profile compact`).
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import os
import shutil
import subprocess
from pathlib import Path

from export_neural_rx import build_keras_resnet, export_model_to_onnx


def import_sionna_blocks():
    """Auto-detect Sionna 1.x (`sionna.phy`) vs Sionna 0.x (`sionna`) APIs cleanly."""
    try:
        from sionna.phy.channel import OFDMChannel, PanelArray, subcarrier_frequencies
        from sionna.phy.channel.tr38901 import CDL
        from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
        from sionna.phy.mapping import BinarySource, Demapper, Mapper
        from sionna.phy.ofdm import (
            LMMSEEqualizer,
            LSChannelEstimator,
            ResourceGrid,
            ResourceGridDemapper,
            ResourceGridMapper,
        )
        from sionna.phy.mimo import StreamManagement
        from sionna.phy.utils import ebnodb2no
        api = "sionna.phy (1.x)"
    except ImportError:
        from sionna.channel import OFDMChannel, subcarrier_frequencies
        from sionna.channel.tr38901 import CDL, PanelArray
        from sionna.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
        from sionna.mapping import Demapper, Mapper
        from sionna.mimo import StreamManagement
        from sionna.ofdm import (
            LMMSEEqualizer,
            LSChannelEstimator,
            ResourceGrid,
            ResourceGridDemapper,
            ResourceGridMapper,
        )
        from sionna.utils import BinarySource, ebnodb2no
        api = "sionna (0.x)"

    return {
        "api": api,
        "OFDMChannel": OFDMChannel,
        "PanelArray": PanelArray,
        "CDL": CDL,
        "LDPC5GEncoder": LDPC5GEncoder,
        "LDPC5GDecoder": LDPC5GDecoder,
        "BinarySource": BinarySource,
        "Mapper": Mapper,
        "Demapper": Demapper,
        "ResourceGrid": ResourceGrid,
        "ResourceGridMapper": ResourceGridMapper,
        "ResourceGridDemapper": ResourceGridDemapper,
        "LSChannelEstimator": LSChannelEstimator,
        "LMMSEEqualizer": LMMSEEqualizer,
        "StreamManagement": StreamManagement,
        "ebnodb2no": ebnodb2no,
        "subcarrier_frequencies": subcarrier_frequencies,
    }


def load_cudart():
    for lib in [
        "/usr/local/cuda/lib64/libcudart.so",
        "libcudart.so",
        "libcudart.so.12",
        "libcudart.so.13",
    ]:
        try:
            return ctypes.CDLL(lib)
        except OSError:
            continue
    raise RuntimeError("Could not load libcudart.so")


def main() -> None:
    parser = argparse.ArgumentParser(description="BorrowPHY 3GPP CDL-C + 5G NR LDPC BLER Evaluation")
    parser.add_argument("--train-steps", type=int, default=400, help="CDL-C training steps on GPU")
    parser.add_argument("--eval-blocks", type=int, default=160, help="Transport blocks per SNR point")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--speed", type=float, default=10.0, help="UE mobility speed (m/s) for CDL-C")
    parser.add_argument("--out-dir", type=Path, default=Path("sionna_model/artifacts_cdlc"))
    parser.add_argument("--out-csv", type=Path, default=Path("sionna_model/artifacts_cdlc/cdlc_ldpc_bler.csv"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    import numpy as np
    import tensorflow as tf
    import tf2onnx

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    S = import_sionna_blocks()
    print(f"[BorrowPHY/CDL-C] Loaded NVIDIA Sionna via {S['api']}")

    # 5G NR PUSCH 6 RB compact slot (14 OFDM symbols x 72 subcarriers, 2 RX antennas, 16-QAM, R=0.5 LDPC)
    num_rx_ant = 2
    num_ofdm_symbols = 14
    num_subcarriers = 72
    num_bits_per_symbol = 4  # 16-QAM
    coderate = 0.5
    carrier_frequency = 3.5e9
    subcarrier_spacing = 30e3  # 5G NR mu=1
    delay_spread = 300e-9

    rg = S["ResourceGrid"](
        num_ofdm_symbols=num_ofdm_symbols,
        fft_size=num_subcarriers,
        subcarrier_spacing=subcarrier_spacing,
        num_tx=1,
        num_streams_per_tx=1,
        cyclic_prefix_length=6,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[2, 11],
    )
    sm = S["StreamManagement"](np.array([[1]]), 1)

    n_coded = int(rg.num_data_symbols * num_bits_per_symbol)
    k_info = int(n_coded * coderate)
    print(f"[BorrowPHY/CDL-C] Grid: 14x72 (6 RB), data_syms={int(rg.num_data_symbols)}, LDPC(k={k_info}, n={n_coded}, R={coderate})")

    is_v1 = S["api"].startswith("sionna.phy")

    def s_call(fn, *cargs):
        return fn(*cargs) if is_v1 else fn(list(cargs))

    # Build data-RE boolean mask [14, 72] so neural receiver LLRs map directly to coded bits
    pilot_mask = np.asarray(rg.pilot_pattern.mask)[0, 0]  # [14, 72], 1=pilot, 0=data
    data_mask = (pilot_mask == 0)  # [14, 72]
    data_indices = np.flatnonzero(data_mask.reshape(-1))
    assert len(data_indices) == int(rg.num_data_symbols)

    ut_array = S["PanelArray"](
        num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
        polarization_type="V", antenna_pattern="omni", carrier_frequency=carrier_frequency,
    )
    bs_array = S["PanelArray"](
        num_rows_per_panel=1, num_cols_per_panel=num_rx_ant, polarization="single",
        polarization_type="V", antenna_pattern="38.901", carrier_frequency=carrier_frequency,
    )
    cdl = S["CDL"](
        model="C", delay_spread=delay_spread, carrier_frequency=carrier_frequency,
        ut_array=ut_array, bs_array=bs_array, direction="uplink",
        min_speed=args.speed, max_speed=args.speed,
    )
    channel = S["OFDMChannel"](cdl, rg, add_awgn=True, normalize_channel=True, return_channel=False)

    binary_source = S["BinarySource"]()
    encoder = S["LDPC5GEncoder"](k_info, n_coded)
    decoder = S["LDPC5GDecoder"](encoder, num_iter=20)
    mapper = S["Mapper"]("qam", num_bits_per_symbol)
    rg_mapper = S["ResourceGridMapper"](rg)
    ls_est = S["LSChannelEstimator"](rg, interpolation_type="nn")
    lmmse_eq = S["LMMSEEqualizer"](rg, sm)
    demapper = S["Demapper"]("app", "qam", num_bits_per_symbol)

    def complex_grid_to_nchw(y_complex: tf.Tensor) -> tf.Tensor:
        # y_complex: [B, 1, N_rx, 14, 72] -> [B, 2*N_rx, 14, 72] real/imag stacked
        y_sq = tf.squeeze(y_complex, axis=1)  # [B, N_rx, 14, 72]
        return tf.concat([tf.math.real(y_sq), tf.math.imag(y_sq)], axis=1)

    def extract_data_llrs(full_llrs: tf.Tensor) -> tf.Tensor:
        # full_llrs: [B, 14, 72, 4] -> [B, n_coded]
        b_sz = tf.shape(full_llrs)[0]
        flat_re = tf.reshape(full_llrs, [b_sz, num_ofdm_symbols * num_subcarriers, num_bits_per_symbol])
        data_re = tf.gather(flat_re, data_indices, axis=1)
        return tf.reshape(data_re, [b_sz, n_coded])

    # Build ResNet-2D Neural Receiver (exact same architecture & I/O contract as BorrowPHY compact profile)
    model_f32 = build_keras_resnet(
        in_ch=2 * num_rx_ant,
        n_sym=num_ofdm_symbols,
        n_sc=num_subcarriers,
        bits=num_bits_per_symbol,
        batch_size=None,
        num_res_blocks=4,
        channels=64,
        fp16_io=False,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=1.5e-3)
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    @tf.function
    def train_step(ebno_db_batch):
        b_sz = tf.shape(ebno_db_batch)[0]
        no = S["ebnodb2no"](ebno_db_batch, num_bits_per_symbol, coderate, rg)
        info_bits = binary_source([b_sz, 1, 1, k_info])
        codewords = encoder(info_bits)  # [B, 1, 1, n_coded]
        x_syms = mapper(codewords)
        x_rg = rg_mapper(x_syms)
        y_rg = s_call(channel, x_rg, no)
        iq_nchw = complex_grid_to_nchw(y_rg)
        target_bits = tf.reshape(codewords, [b_sz, n_coded])

        with tf.GradientTape() as tape:
            pred_full = model_f32(iq_nchw, training=True)
            pred_coded = extract_data_llrs(pred_full)
            loss = bce(target_bits, pred_coded)
        grads = tape.gradient(loss, model_f32.trainable_variables)
        optimizer.apply_gradients(zip(grads, model_f32.trainable_variables))
        return loss

    print(f"[BorrowPHY/CDL-C] Training ResNet-2D Neural Receiver on 3GPP CDL-C ({args.train_steps} steps, speed={args.speed} m/s)...")
    for step in range(args.train_steps):
        ebno_batch = tf.random.uniform([args.batch_size], minval=-2.0, maxval=14.0, dtype=tf.float32)
        loss = train_step(ebno_batch)
        if (step + 1) % max(1, args.train_steps // 8) == 0:
            print(f"  step {step + 1:4d}/{args.train_steps} | CDL-C BCE loss = {float(loss):.4f}")

    # Export fixed-batch (B=1) FP32 & strongly-typed FP16 ONNX models
    model_f32_b1 = build_keras_resnet(2 * num_rx_ant, 14, 72, 4, batch_size=1, num_res_blocks=4, channels=64, fp16_io=False)
    model_f32_b1.set_weights(model_f32.get_weights())
    onnx_f32 = args.out_dir / "cdlc_rx_fp32.onnx"
    export_model_to_onnx(
        model_f32_b1, onnx_f32,
        (tf.TensorSpec((1, 2 * num_rx_ant, 14, 72), tf.float32, name="iq_grid"),),
        tf, tf2onnx,
    )

    model_f16_b1 = build_keras_resnet(2 * num_rx_ant, 14, 72, 4, batch_size=1, num_res_blocks=4, channels=64, fp16_io=True)
    model_f16_b1.set_weights(model_f32.get_weights())
    onnx_f16 = args.out_dir / "cdlc_rx_fp16.onnx"
    export_model_to_onnx(
        model_f16_b1, onnx_f16,
        (tf.TensorSpec((1, 2 * num_rx_ant, 14, 72), tf.float16, name="iq_grid"),),
        tf, tf2onnx,
    )

    # Save Rust parity vectors for direct borrow-phy-bench --dtype f16 verification
    no_sample = S["ebnodb2no"](tf.constant([8.0], dtype=tf.float32), num_bits_per_symbol, coderate, rg)
    y_sample = s_call(channel, rg_mapper(mapper(encoder(binary_source([1, 1, 1, k_info])))), no_sample)
    iq_sample = complex_grid_to_nchw(y_sample).numpy().astype(np.float32)
    llr_sample = model_f32_b1(iq_sample, training=False).numpy().astype(np.float32)
    iq_sample.tofile(args.out_dir / "iq_input.bin")
    llr_sample.tofile(args.out_dir / "llr_expected.bin")

    # Compile TensorRT 11.5 strongly-typed FP16 engine
    trtexec = shutil.which("trtexec") or shutil.which("/usr/src/tensorrt/bin/trtexec")
    assert trtexec, "trtexec not found"
    engine_f16 = args.out_dir / "cdlc_rx_fp16.engine"
    res = subprocess.run(
        [trtexec, f"--onnx={onnx_f16}", f"--saveEngine={engine_f16}", "--stronglyTyped"],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        print("trtexec --stronglyTyped failed, retrying without --stronglyTyped...")
        print(res.stderr[-1000:])
        res = subprocess.run(
            [trtexec, f"--onnx={onnx_f16}", f"--saveEngine={engine_f16}"],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, f"trtexec failed:\n{res.stdout[-1200:]}\n{res.stderr[-1200:]}"
    print(f"[BorrowPHY/CDL-C] Built FP16 TensorRT engine: {engine_f16} ({os.path.getsize(engine_f16)/1e6:.2f} MB)")

    # Prepare TensorRT FP16 execution context for SNR sweep
    import tensorrt as trt

    cudart = load_cudart()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_f16, "rb") as f:
        trt_engine = runtime.deserialize_cuda_engine(f.read())
    assert trt_engine is not None
    trt_ctx = trt_engine.create_execution_context()

    iq_nbytes = 1 * (2 * num_rx_ant) * 14 * 72 * 2  # FP16 = 2 bytes
    llr_nbytes = 1 * 14 * 72 * 4 * 2  # FP16 = 2 bytes
    d_iq = ctypes.c_void_p()
    d_llr = ctypes.c_void_p()
    assert cudart.cudaMalloc(ctypes.byref(d_iq), ctypes.c_size_t(iq_nbytes)) == 0
    assert cudart.cudaMalloc(ctypes.byref(d_llr), ctypes.c_size_t(llr_nbytes)) == 0
    stream = ctypes.c_void_p()
    assert cudart.cudaStreamCreate(ctypes.byref(stream)) == 0
    trt_ctx.set_tensor_address("iq_grid", d_iq.value)
    trt_ctx.set_tensor_address("llrs", d_llr.value)

    def run_trt_f16_batch(iq_batch_f32: np.ndarray) -> np.ndarray:
        bsz = iq_batch_f32.shape[0]
        outs = np.empty((bsz, 14, 72, 4), dtype=np.float32)
        out_f16 = np.empty((1, 14, 72, 4), dtype=np.float16)
        for i in range(bsz):
            inp_f16 = np.ascontiguousarray(iq_batch_f32[i : i + 1].astype(np.float16))
            assert cudart.cudaMemcpyAsync(d_iq, inp_f16.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(iq_nbytes), 1, stream) == 0
            assert trt_ctx.execute_async_v3(stream.value)
            assert cudart.cudaMemcpyAsync(out_f16.ctypes.data_as(ctypes.c_void_p), d_llr, ctypes.c_size_t(llr_nbytes), 2, stream) == 0
            assert cudart.cudaStreamSynchronize(stream) == 0
            outs[i] = out_f16[0].astype(np.float32)
        return outs

    # Evaluate Classical LMMSE vs. Sionna FP32 Neural Rx vs. BorrowPHY TRT FP16 across Eb/N0
    snr_list = [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
    print("\n=== 3GPP CDL-C + 5G NR LDPC (R=0.5) Coded BLER Comparison ===")
    print(f"{'Eb/N0':>6} | {'BLER LMMSE':>10} | {'BLER FP32':>10} | {'BLER TRT16':>10} | {'LLR MAE':>9} | {'BitAgree':>9}")
    print("-" * 72)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "ebno_db", "blocks",
            "ber_lmmse", "bler_lmmse",
            "ber_sionna_fp32", "bler_sionna_fp32",
            "ber_borrowphy_fp16", "bler_borrowphy_fp16",
            "llr_mae", "bit_agreement_pct",
        ])

        for ebno_db in snr_list:
            no = S["ebnodb2no"](tf.fill([args.eval_blocks], float(ebno_db)), num_bits_per_symbol, coderate, rg)
            info_bits = binary_source([args.eval_blocks, 1, 1, k_info])
            codewords = encoder(info_bits)
            y_rg = s_call(channel, rg_mapper(mapper(codewords)), no)

            # 1. Classical 5G NR LS + LMMSE + APP Demapper + LDPC5GDecoder
            h_hat, err_var = s_call(ls_est, y_rg, no)
            x_hat, no_eff = s_call(lmmse_eq, y_rg, h_hat, err_var, no)
            llr_lmmse = s_call(demapper, x_hat, no_eff)
            b_hat_lmmse = decoder(llr_lmmse)

            # 2. Sionna FP32 Neural Receiver + LDPC5GDecoder
            iq_nchw = complex_grid_to_nchw(y_rg)
            llr_fp32_full = model_f32(iq_nchw, training=False)
            llr_fp32_coded = tf.reshape(extract_data_llrs(llr_fp32_full), [args.eval_blocks, 1, 1, n_coded])
            b_hat_fp32 = decoder(llr_fp32_coded)

            # 3. BorrowPHY TensorRT FP16 Strongly-Typed Engine + LDPC5GDecoder
            llr_trt_full_np = run_trt_f16_batch(iq_nchw.numpy().astype(np.float32))
            llr_trt_coded = tf.reshape(extract_data_llrs(tf.constant(llr_trt_full_np)), [args.eval_blocks, 1, 1, n_coded])
            b_hat_trt = decoder(llr_trt_coded)

            ref_info = info_bits.numpy()

            def metrics(b_hat_t):
                b_hat = b_hat_t.numpy()
                bit_err = (b_hat != ref_info)
                ber = float(bit_err.mean())
                bler = float(bit_err.any(axis=-1).mean())
                return ber, bler

            ber_lm, bler_lm = metrics(b_hat_lmmse)
            ber_fp, bler_fp = metrics(b_hat_fp32)
            ber_tr, bler_tr = metrics(b_hat_trt)

            fp_np = llr_fp32_full.numpy()
            mae = float(np.abs(fp_np - llr_trt_full_np).mean())
            agree = float(((fp_np >= 0.0) == (llr_trt_full_np >= 0.0)).mean() * 100.0)

            w.writerow([
                ebno_db, args.eval_blocks,
                f"{ber_lm:.6e}", f"{bler_lm:.6f}",
                f"{ber_fp:.6e}", f"{bler_fp:.6f}",
                f"{ber_tr:.6e}", f"{bler_tr:.6f}",
                f"{mae:.6e}", f"{agree:.4f}",
            ])
            print(f"{ebno_db:>6.1f} | {bler_lm:>10.4f} | {bler_fp:>10.4f} | {bler_tr:>10.4f} | {mae:>9.3e} | {agree:>8.4f}%")

    cudart.cudaFree(d_iq)
    cudart.cudaFree(d_llr)
    cudart.cudaStreamDestroy(stream)
    print(f"\n[BorrowPHY/CDL-C] Saved 3GPP CDL-C LDPC BLER results to {args.out_csv}")


if __name__ == "__main__":
    main()
