# NVIDIA DevTools Hardware Evidence & Verification Contrast

This directory archives authentic **NVIDIA DevTools proof artifacts** captured directly on an **NVIDIA A100-SXM4-40GB GPU** (`Driver 580.82.07`, `CUDA 13.0`, `TensorRT 11.5.0.63`, `Nsight Systems 2025.3.1.0`, `Nsight Compute 2025.3.1.0`), establishing verifiable research contrast across BorrowPHY's optimizations.

## 1. Hardware & NVIDIA DevTools Attestation

Verbatim `nvidia-smi`, `nvcc --version`, `trtexec --version`, `nsys --version`, and `ncu --version` captured in [`devtools_hardware_attestation.txt`](devtools_hardware_attestation.txt):

<p align="center">
  <img src="devtools_hardware_attestation.svg" alt="NVIDIA A100-SXM4-40GB DevTools Attestation" width="100%"/>
</p>

## 2. NVIDIA Nsight Systems (`nsys`) — Ungraphed `enqueueV3` vs. Captured CUDA Graph Proof

Generated directly from verbatim `nsys stats` outputs ([`nsys_fp16_ungraphed_stats.txt`](nsys_fp16_ungraphed_stats.txt) and [`nsys_fp16_cudagraph_stats.txt`](nsys_fp16_cudagraph_stats.txt)) and open-loop $\mu=2$ measurements ([`cudagraph_and_e2e_l1_contrast.csv`](cudagraph_and_e2e_l1_contrast.csv)):
- Collapses **`8,045` driver launch calls (`46.9 ms`) → `400` `cudaGraphLaunch_v10000` calls (`10.5 ms`)** (**20.1× fewer calls**).
- Cuts open-loop $\mu=2$ (`250 µs`) latency from `128.4 µs` P50 / `253.7 µs` Max (`40.26 µs` jitter, 1 miss) down to **`92.5 µs` P50 / `102.8 µs` Max (`9.17 µs` jitter, 0 misses)**, and runs the **full end-to-end safe L1 stack (`eCPRI BFP9 + CUDA Graph FP16 + HARQ-IR + QC-LDPC + CRC-24A`) in `105.7 µs` P50 / `127.5 µs` Max**.

<p align="center">
  <img src="nsys_a100_cudagraph_proof.svg" alt="NVIDIA Nsight Systems A100 Ungraphed vs Captured CUDA Graph Proof" width="100%"/>
</p>

## 3. NVIDIA Nsight Systems (`nsys`) — TF32/FP32 vs. Strongly-Typed FP16 Half-Bandwidth DMA

Generated directly from verbatim A100 `nsys stats` captures in [`docs/results/nsys_summary.txt`](../results/nsys_summary.txt) and [`docs/results/nsys_fp16_summary.txt`](../results/nsys_fp16_summary.txt):

<p align="center">
  <img src="nsys_a100_tf32_vs_fp16_proof.svg" alt="NVIDIA Nsight Systems A100 TF32 vs FP16 DMA Proof" width="100%"/>
</p>

## 4. 4-RX MIMO + $N_0$-Conditioned DeepRx Zero-Shot OOD Generalization (140,000 LDPC Blocks)

Generated directly from [`mimo_ood_bler_wilson.csv`](mimo_ood_bler_wilson.csv) (`5,000` transport blocks/SNR × 7 SNRs × 4 channel domains, exact 95% Wilson Score CIs, plus A100 Classical GPU LS+LMMSE latency `2,960.6 µs` P50 vs. BorrowPHY CUDA-Graph `92.5 µs` = **32.0× faster**):

<p align="center">
  <img src="mimo_ood_bler_wilson.svg" alt="4-RX MIMO OOD Generalization 95% Wilson CI Chart" width="100%"/>
</p>

## 5. Archived Interactive `.nsys-rep` Timeline Traces & TensorRT Layer Profile

- **TensorRT 11.5 Per-Layer Profile (`trtexec --dumpProfile --useCudaGraph`)**: [`trtexec_fp16_cudagraph_profile.txt`](trtexec_fp16_cudagraph_profile.txt)
- **Raw Nsight Systems GUI Traces (`.nsys-rep` + `.sqlite`)**: Archived in `Google Drive/BorrowPHY/evidence/` (`borrowphy_fp16_ungraphed.nsys-rep` & `borrowphy_fp16_cudagraph.nsys-rep`, captured with `--trace=cuda,nvtx,osrt --cuda-graph-trace=node` via [`BorrowPHY_Colab_v5_Industry_Grade_Eval.ipynb`](../../notebooks/BorrowPHY_Colab_v5_Industry_Grade_Eval.ipynb)). Open both files side-by-side in the **NVIDIA Nsight Systems Desktop GUI** to inspect the zoomed GPU stream timeline.
