#!/usr/bin/env python3
"""
BorrowPHY — Upgrade B: Real 3GPP TR 38.901 CDL-C + 5G NR LDPC Coded BLER Evaluation.

Supports NVIDIA Sionna's PyTorch backend (Sionna 1.x/2.x on `cuda:0`) natively.
Trains a 4-block 2D ResNet 5G NR PUSCH Neural Receiver directly on 3GPP CDL-C high-mobility
fading channels (3.5 GHz, 300 ns delay spread, 10 m/s UE speed, 14x72 6-RB grid, 16-QAM,
5G NR LDPC R=0.5), exports strongly-typed FP16 ONNX, compiles the TensorRT 11.5 FP16 engine,
and compares coded BLER across Eb/N0 = -2..+14 dB for three receivers:
  1. Classical 5G NR Baseline: LS Channel Estimation + LMMSE Equalization + APP Demapper + LDPC5GDecoder
  2. Sionna FP32 Neural Receiver + LDPC5GDecoder
  3. BorrowPHY TensorRT 11.5 FP16 Strongly-Typed Engine + LDPC5GDecoder
"""

from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import os
import shutil
import subprocess
from pathlib import Path


def import_sionna_blocks():
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import CDL, PanelArray
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.mimo import StreamManagement
    from sionna.phy.ofdm import (
        LMMSEEqualizer,
        LSChannelEstimator,
        ResourceGrid,
        ResourceGridMapper,
    )
    from sionna.phy.utils import ebnodb2no

    return {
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
        "LSChannelEstimator": LSChannelEstimator,
        "LMMSEEqualizer": LMMSEEqualizer,
        "StreamManagement": StreamManagement,
        "ebnodb2no": ebnodb2no,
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


def to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    import numpy as np

    return np.asarray(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="BorrowPHY 3GPP CDL-C + 5G NR LDPC BLER Evaluation")
    parser.add_argument("--train-steps", type=int, default=600, help="CDL-C training steps on GPU")
    parser.add_argument("--eval-blocks", type=int, default=200, help="Transport blocks per SNR point")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--speed", type=float, default=10.0, help="UE mobility speed (m/s) for CDL-C")
    parser.add_argument("--out-dir", type=Path, default=Path("sionna_model/artifacts_cdlc"))
    parser.add_argument("--out-csv", type=Path, default=Path("sionna_model/artifacts_cdlc/cdlc_ldpc_bler.csv"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    S = import_sionna_blocks()
    print("[BorrowPHY/CDL-C] Loaded NVIDIA Sionna (PyTorch CUDA backend)")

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
    device = rg.pilot_pattern.mask.device if hasattr(rg.pilot_pattern.mask, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BorrowPHY/CDL-C] Device={device} | Grid: 14x72 (6 RB), data_syms={int(rg.num_data_symbols)}, LDPC(k={k_info}, n={n_coded}, R={coderate})")

    pilot_mask = to_numpy(rg.pilot_pattern.mask)[0, 0]  # [14, 72]
    data_indices_np = np.flatnonzero((pilot_mask == 0).reshape(-1))
    data_indices = torch.tensor(data_indices_np, dtype=torch.long, device=device)
    assert len(data_indices_np) == int(rg.num_data_symbols)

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

    class ResBlock2D(nn.Module):
        def __init__(self, ch: int, dilation_w: int = 2):
            super().__init__()
            self.bn1 = nn.BatchNorm2d(ch)
            self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(ch)
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=(1, dilation_w), dilation=(1, dilation_w))

        def forward(self, x):
            h = self.conv1(F.relu(self.bn1(x)))
            h = self.conv2(F.relu(self.bn2(h)))
            return x + h

    class NeuralRxResNet2D(nn.Module):
        """Matches BorrowPHY I/O schema: [B, 2*N_rx, 14, 72] -> [B, 14, 72, 4]."""

        def __init__(self, in_ch: int = 4, ch: int = 64, bits: int = 4, num_blocks: int = 4):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            )
            self.blocks = nn.Sequential(*[ResBlock2D(ch, dilation_w=2) for _ in range(num_blocks)])
            self.head = nn.Conv2d(ch, bits, kernel_size=1)

        def forward(self, iq_grid):
            x = self.stem(iq_grid)
            x = self.blocks(x)
            x = self.head(x)  # [B, bits, 14, 72]
            return x.permute(0, 2, 3, 1).contiguous()  # [B, 14, 72, bits]

    def complex_grid_to_nchw(y_complex: torch.Tensor) -> torch.Tensor:
        y_sq = y_complex.squeeze(1)  # [B, N_rx, 14, 72]
        return torch.cat([y_sq.real, y_sq.imag], dim=1).float()

    def extract_data_llrs(full_llrs: torch.Tensor) -> torch.Tensor:
        bsz = full_llrs.shape[0]
        flat_re = full_llrs.reshape(bsz, num_ofdm_symbols * num_subcarriers, num_bits_per_symbol)
        data_re = flat_re.index_select(dim=1, index=data_indices)
        return data_re.reshape(bsz, n_coded)

    model = NeuralRxResNet2D(in_ch=2 * num_rx_ant, ch=64, bits=num_bits_per_symbol, num_blocks=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.train_steps, eta_min=3e-4)

    print(f"[BorrowPHY/CDL-C] Training PyTorch ResNet-2D Neural Receiver on 3GPP CDL-C ({args.train_steps} steps, speed={args.speed} m/s)...")
    model.train()
    for step in range(args.train_steps):
        ebno_batch = torch.empty(args.batch_size, device=device).uniform_(-2.0, 14.0)
        no = S["ebnodb2no"](ebno_batch, num_bits_per_symbol, coderate, rg)
        with torch.no_grad():
            info_bits = binary_source([args.batch_size, 1, 1, k_info])
            codewords = encoder(info_bits)
            y_rg = channel(rg_mapper(mapper(codewords)), no)
            iq_nchw = complex_grid_to_nchw(y_rg)
            target_bits = codewords.reshape(args.batch_size, n_coded).float()

        optimizer.zero_grad(set_to_none=True)
        pred_full = model(iq_nchw)
        pred_coded = extract_data_llrs(pred_full)
        loss = F.binary_cross_entropy_with_logits(pred_coded, target_bits)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (step + 1) % max(1, args.train_steps // 8) == 0:
            print(f"  step {step + 1:4d}/{args.train_steps} | CDL-C BCE loss = {loss.item():.4f}")

    model.eval()

    # Export strongly-typed FP16 ONNX (BatchNorm folds cleanly into Conv2D in TensorRT!)
    model_f16 = copy.deepcopy(model).half().to(device).eval()
    onnx_f16 = args.out_dir / "cdlc_rx_fp16.onnx"
    dummy_f16 = torch.randn(1, 2 * num_rx_ant, 14, 72, device=device, dtype=torch.float16)
    torch.onnx.export(
        model_f16,
        dummy_f16,
        str(onnx_f16),
        input_names=["iq_grid"],
        output_names=["llrs"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[BorrowPHY/CDL-C] Exported strongly-typed FP16 ONNX: {onnx_f16}")

    # Dump Rust FP32 ground-truth parity vectors from real 3GPP CDL-C slot
    with torch.no_grad():
        no_s = S["ebnodb2no"](torch.tensor([8.0], device=device), num_bits_per_symbol, coderate, rg)
        y_s = channel(rg_mapper(mapper(encoder(binary_source([1, 1, 1, k_info])))), no_s)
        iq_s = complex_grid_to_nchw(y_s)
        llr_s = model(iq_s)
    to_numpy(iq_s).astype(np.float32).tofile(args.out_dir / "iq_input.bin")
    to_numpy(llr_s).astype(np.float32).tofile(args.out_dir / "llr_expected.bin")

    # Compile TensorRT 11.5 strongly-typed FP16 engine
    trtexec = shutil.which("trtexec") or shutil.which("/usr/src/tensorrt/bin/trtexec")
    assert trtexec, "trtexec not found"
    engine_f16 = args.out_dir / "cdlc_rx_fp16.engine"
    res = subprocess.run(
        [trtexec, f"--onnx={onnx_f16}", f"--saveEngine={engine_f16}", "--stronglyTyped"],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        print("Retrying without --stronglyTyped...")
        res = subprocess.run(
            [trtexec, f"--onnx={onnx_f16}", f"--saveEngine={engine_f16}"],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, f"trtexec failed:\n{res.stdout[-1200:]}\n{res.stderr[-1200:]}"
    print(f"[BorrowPHY/CDL-C] Built TensorRT FP16 engine: {engine_f16} ({os.path.getsize(engine_f16)/1e6:.2f} MB)")

    # Prepare TensorRT FP16 execution context for SNR sweep
    import tensorrt as trt

    cudart = load_cudart()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_f16, "rb") as f:
        trt_engine = runtime.deserialize_cuda_engine(f.read())
    assert trt_engine is not None
    trt_ctx = trt_engine.create_execution_context()

    iq_nbytes = 1 * (2 * num_rx_ant) * 14 * 72 * 2
    llr_nbytes = 1 * 14 * 72 * 4 * 2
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

        with torch.no_grad():
            for ebno_db in snr_list:
                no = S["ebnodb2no"](torch.full((args.eval_blocks,), float(ebno_db), device=device), num_bits_per_symbol, coderate, rg)
                info_bits = binary_source([args.eval_blocks, 1, 1, k_info])
                codewords = encoder(info_bits)
                y_rg = channel(rg_mapper(mapper(codewords)), no)

                # 1. Classical 5G NR LS + LMMSE + APP Demapper + LDPC5GDecoder
                h_hat, err_var = ls_est(y_rg, no)
                x_hat, no_eff = lmmse_eq(y_rg, h_hat, err_var, no)
                llr_lmmse = demapper(x_hat, no_eff)
                b_hat_lmmse = decoder(llr_lmmse)

                # 2. Sionna FP32 Neural Receiver + LDPC5GDecoder
                iq_nchw = complex_grid_to_nchw(y_rg)
                llr_fp32_full = model(iq_nchw)
                llr_fp32_coded = extract_data_llrs(llr_fp32_full).reshape(args.eval_blocks, 1, 1, n_coded)
                b_hat_fp32 = decoder(llr_fp32_coded)

                # 3. BorrowPHY TensorRT FP16 Strongly-Typed Engine + LDPC5GDecoder
                llr_trt_full_np = run_trt_f16_batch(to_numpy(iq_nchw).astype(np.float32))
                llr_trt_full = torch.from_numpy(llr_trt_full_np).to(device)
                llr_trt_coded = extract_data_llrs(llr_trt_full).reshape(args.eval_blocks, 1, 1, n_coded)
                b_hat_trt = decoder(llr_trt_coded)

                ref_info = to_numpy(info_bits)

                def metrics(b_hat_t):
                    b_hat = to_numpy(b_hat_t)
                    bit_err = (b_hat != ref_info)
                    ber = float(bit_err.mean())
                    bler = float(bit_err.any(axis=-1).mean())
                    return ber, bler

                ber_lm, bler_lm = metrics(b_hat_lmmse)
                ber_fp, bler_fp = metrics(b_hat_fp32)
                ber_tr, bler_tr = metrics(b_hat_trt)

                fp_np = to_numpy(llr_fp32_full)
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
