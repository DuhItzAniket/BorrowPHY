# NVIDIA DevTools Hardware Evidence & Verification Contrast

This directory archives authentic **NVIDIA DevTools proof artifacts** (raw hardware logs, `.nsys-rep` timeline traces on Google Drive, and rendered SVG/PNG proof cards) establishing verifiable research contrast across BorrowPHY's optimizations.

## 1. Verified NVIDIA A100 Nsight Systems (`nsys`) Proof — TF32/FP32 vs. Strongly-Typed FP16 DMA

Generated directly from real NVIDIA A100-SXM4 (`CUDA 12+`, `TensorRT 11.5`) `nsys stats` captures in [`docs/results/nsys_summary.txt`](../results/nsys_summary.txt) and [`docs/results/nsys_fp16_summary.txt`](../results/nsys_fp16_summary.txt):

<p align="center">
  <img src="nsys_a100_tf32_vs_fp16_proof.svg" alt="NVIDIA Nsight Systems A100 TF32 vs FP16 DMA Proof" width="100%"/>
</p>

## 2. Capturing Full v3.0 DevTools Proof Screenshots (Colab+ A100 / L4 + Desktop Nsight GUI)

Run **[`notebooks/BorrowPHY_Colab_v5_Industry_Grade_Eval.ipynb`](../../notebooks/BorrowPHY_Colab_v5_Industry_Grade_Eval.ipynb)** to automatically capture and sync to `Google Drive/BorrowPHY/evidence/`:

1. **`devtools_hardware_attestation.{txt,png}`** — Verbatim `nvidia-smi`, `nvcc --version`, `trtexec --version`, `nsys --version`, and `ncu --version` output proving authentic NVIDIA hardware & toolkit versions.
2. **`borrowphy_fp16_ungraphed.nsys-rep` vs. `borrowphy_fp16_cudagraph.nsys-rep`** — Raw Nsight Systems traces captured with `--trace=cuda,nvtx,osrt --cuda-graph-trace=node` (plus `nsys_fp16_{ungraphed,cudagraph}_proof.png` auto-rendered directly from `nsys stats`).
   - **For Official GUI Screenshots**: Download both `.nsys-rep` files from Google Drive and open them side-by-side in the **NVIDIA Nsight Systems Desktop GUI** to screenshot the zoomed CUDA stream timeline contrasting `enqueueV3` per-kernel launch gaps vs. single-call `cudaGraphLaunch` packed GPU execution.
3. **`trtexec_fp16_cudagraph_profile.txt`** — TensorRT 11 per-layer profiler output verifying `sm80_xmma_f16f16` Tensor Core fusion and `BatchNorm2d` folding.
4. **`mimo_ood_bler_wilson.csv`** — 4-RX MIMO + $N_0$-conditioned DeepRx OOD generalization (`CDL-A/C/D`, `50 m/s`, `>= 5,000` blocks/SNR, 95% Wilson CIs) + Classical GPU LMMSE latency baseline.
