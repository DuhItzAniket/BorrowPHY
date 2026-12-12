<div align="center">

# BorrowPHY

### Memory-Safe, Zero-Copy Rust Runtime for NVIDIA Sionna Neural Receivers via TensorRT

[![CI](https://github.com/DuhItzAniket/BorrowPHY/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/BorrowPHY/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021%20%7C%20MSRV%201.75-orange?logo=rust)](https://www.rust-lang.org/)
[![CUDA / TensorRT](https://img.shields.io/badge/NVIDIA-CUDA%2012%2B%20%7C%20TensorRT%2010-76B900?logo=nvidia)](https://developer.nvidia.com/tensorrt)
[![Unsafe TCB](https://img.shields.io/badge/unsafe%20TCB-103%20LOC%20(3.97%25)-brightgreen)](#unsafe-rust-tcb-audit)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DuhItzAniket/BorrowPHY/blob/main/notebooks/BorrowPHY_Colab_v3_Full_Paper_Eval.ipynb)

*Eliminating C++ Baseband Memory & Stream Data-Race Bugs in GPU-Accelerated 6G AI-RAN Physical-Layer Pipelines*

</div>

---

## Overview

Neural receivers trained in **NVIDIA Sionna** jointly replace classical channel estimation, equalization, and soft demapping with a single deep neural network, outperforming traditional 5G/6G receivers in high-mobility and low-pilot regimes. Deploying them into real-time base stations, however, forces teams to rewrite I/Q ingestion, pinned DMA ring buffers, CUDA stream orchestration, and TensorRT execution in memory-unsafe C++ — where a single use-after-free, buffer overrun, or asynchronous DMA race can silently corrupt adjacent user payloads or crash the radio unit.

**BorrowPHY** is an academic research prototype targeting **USENIX ATC / IEEE ICMLCN / IEEE Wireless Communications Letters** (developed within the **NVIDIA 6G Developers Program**). It proves that Rust's ownership model, borrow checker, and zero-cost typestates can wrap **NVIDIA CUDA 12+** and **TensorRT 10/11 (`enqueueV3`)** with **zero-copy DMA efficiency**, **zero steady-state heap allocations**, and **compile-time elimination of asynchronous CPU–GPU memory bugs**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["1. Offline Training & Export (Python / Sionna)"]
        Sionna["NVIDIA Sionna\n5G NR PUSCH ResNet-2D\n[B, 2*N_rx, N_sym, N_sc]"]
        ONNX["tf2onnx (Opset 17)\nneural_rx.onnx"]
        TRTPlan["trtexec\nneural_rx_fp16.engine"]
        Sionna --> ONNX --> TRTPlan
    end

    subgraph ZephIQ["2. crates/zeph-iq (ZephIQ)"]
        Pool["SlotPool\nPage-Locked Host + Device Buffers\n+ Lock-Free SpscIndexRing"]
        Pinned["PinnedSlot&lt;'pool&gt;\n(HostPinned)"]
        InFlight["InFlightSlot&lt;'pool&gt;\n(DeviceInFlight)"]
        Completed["CompletedSlot&lt;'pool&gt;\n(Completed)"]
        Pool --> Pinned
        Pinned -- "submit_h2d(self, &stream)" --> InFlight
        InFlight -- "synchronize(self)" --> Completed
        Completed -- "Drop / recycle()" --> Pool
    end

    subgraph ClaspRX["3. crates/clasp-rx (ClaspRX)"]
        Engine["NeuralRxEngine\nLoad-Time Shape & Dtype Validator"]
        Ctx["ExecutionContext&lt;'engine&gt;\nZero-Copy enqueue_slot() -> enqueueV3"]
        Engine --> Ctx
    end

    subgraph Core["4. crates/borrow-phy-core (#![forbid(unsafe_code)])"]
        Pipe["TripleBufferedPipeline\nClosed-Loop Saturation & Open-Loop RAN\n(1, 2, 3, 4, 8 Concurrent CUDA Streams)"]
        Parity["Numerical Parity Verifier\nMAE / MaxAE / RMSE / Sign Parity"]
    end

    subgraph Bench["5. crates/borrow-phy-bench"]
        Hist["LatencyHistogram + Optional NVTX\nP50 / P99 / P99.9 / Jitter / Mbps / Drops"]
    end

    TRTPlan -. "RAII Deserialize" .-> Engine
    InFlight -- "DeviceSlotBindings\n(Zero-Copy GPU Ptrs)" --> Ctx
    Ctx -- "Async D2H + CudaEvent" --> InFlight
    ZephIQ --> Pipe
    ClaspRX --> Pipe
    Completed -- "Zero-Copy &[f32] LLRs" --> Parity
    Pipe --> Hist
```

---

## Typestate Buffer Ownership (`zeph-iq`)

BorrowPHY encodes asynchronous CUDA DMA and event synchronization directly in Rust's type system:

```mermaid
stateDiagram-v2
    [*] --> HostPinned: SlotPool::try_acquire()
    HostPinned --> DeviceInFlight: submit_h2d(self, &stream)\n[Consumes host write access]
    DeviceInFlight --> DeviceInFlight: clasp_rx::enqueue_slot()\n+ enqueue_d2h(&stream)
    DeviceInFlight --> Completed: synchronize(self)\n[Waits on CudaEvent]
    Completed --> HostPinned: recycle(self)
    Completed --> [*]: drop() -> SpscIndexRing
```

### Empirical Safety & Sanitizer Overhead Study (GCC 13.3 ASan / TSan)

Verified automatically by [`scripts/run_sanitizer_study.py`](scripts/run_sanitizer_study.py) against all 5 baseband memory/stream hazards in [`bug_injection.cpp`](crates/borrow-phy-core/cpp_baseline/bug_injection.cpp):

| # | Baseband Hazard | BorrowPHY (Safe Rust) | C++17 (`-O3 -Werror`) | C++17 + ASan (`2.79×` slower) | C++17 + TSan (`9.17×` slower) |
|---:|---|---|---|---|---|
| 1 | Concurrent H2D write race | **Rejected (Compile-Time)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime*) |
| 2 | `SlotPool` use-after-free | **Rejected (Compile-Time)** | MISSED (Silent) | Caught (Runtime) | Caught (Runtime) |
| 3 | Premature LLR read race | **Rejected (Compile-Time)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime*) |
| 4 | Double-stream submit race | **Rejected (Compile-Time)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime*) |
| 5 | `ICudaEngine` use-after-free | **Rejected (Compile-Time)** | Crash (`SIGSEGV`) | Caught (Runtime) | Caught (Runtime) |

*\*TSan detects host-thread races only; hardware PCIe DMA controllers operate outside CPU thread instrumentation and bypass both ASan and TSan on real GPUs.*

---

## `unsafe`-Rust TCB Audit

All raw CUDA runtime and TensorRT 10/11 FFI calls are strictly isolated in private `ffi.rs` modules with explicit `// SAFETY:` invariants. `borrow-phy-core` enforces `#![forbid(unsafe_code)]`.

Verified automatically on every commit by [`scripts/audit_unsafe.py`](scripts/audit_unsafe.py):

| Crate | Code LOC | `unsafe` LOC | `unsafe` Blocks | `unsafe` % | Policy |
|---|---:|---:|---:|---:|---|
| `zeph-iq` | 1,017 | 69 | 37 | 6.78% | `#![deny(unsafe_code)]` outside `ffi.rs` |
| `clasp-rx` | 726 | 28 | 11 | 3.86% | `#![deny(unsafe_code)]` outside `ffi.rs` |
| `borrow-phy-core` | 389 | **0** | **0** | **0.00%** | `#![forbid(unsafe_code)]` |
| `borrow-phy-bench` | 465 | 6 | 2 | 1.29% | Optional `nvtx` feature only |
| **TOTAL** | **2,597** | **103** | **50** | **3.97%** | **Budget: `< 300` LOC (PASS)** |

---

## Real NVIDIA A100 GPU Evaluation (Python Sionna vs. C++17 vs. BorrowPHY Rust)

Measured on an **NVIDIA A100 (`sm_80`) GPU** with **CUDA 12+ and TensorRT 11.5** across three 5G NR PUSCH bandwidth profiles (`6 RB` compact, `51 RB / 20 MHz`, and `273 RB / 100 MHz wideband`):

<p align="center">
  <img src="docs/results/three_way_speedup.svg" alt="BorrowPHY 3-Way A100 Throughput Scaling Across 5G NR Bandwidths" width="780"/>
</p>

### 1. Three-Way Comparison Across 5G NR Bandwidths

| 5G NR Profile | Runtime | Streams | Throughput (slots/s) | Coded Mbps | P50 (µs) | P99.9 (µs) | Speedup vs. Eager | vs. Graph |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **6 RB Compact** (2 RX, 16-QAM) | Python Sionna (Eager) | 1 | 21.3 | 0.09 | 46,851.8 | 52,739.3 | 1.0× | 0.06× |
| | Python Sionna (`@tf.function`) | 1 | 384.7 | 1.55 | 2,586.6 | 3,714.7 | 18.1× | 1.00× |
| | C++17 TensorRT 11.5 | 2 | 3,876.8 | 15.63 | 506.9 | 792.7 | 182.4× | 10.08× |
| | **BorrowPHY (Safe Rust)** | **2** | **3,942.6** | **15.90** | **504.1** | **736.1** | **185.5×** | **10.25×** |
| **51 RB / 20 MHz** (4 RX, 16-QAM) | Python Sionna (Eager) | 1 | 21.6 | 0.74 | 45,955.0 | 48,693.5 | 1.0× | 0.06× |
| | Python Sionna (`@tf.function`) | 1 | 351.8 | 12.06 | 2,797.7 | 4,112.4 | 16.3× | 1.00× |
| | C++17 TensorRT 11.5 | 3 | 3,504.3 | 120.10 | 852.2 | 1,204.2 | 162.0× | 9.96× |
| | **BorrowPHY (Safe Rust)** | **3** | **3,520.9** | **120.67** | **844.8** | **1,271.1** | **162.8×** | **10.01×** |
| **273 RB / 100 MHz** (4 RX, 64-QAM) | Python Sionna (Eager) | 1 | 20.6 | 5.68 | 48,190.6 | 52,310.5 | 1.0× | 0.09× |
| | Python Sionna (`@tf.function`) | 1 | 220.1 | 60.56 | 4,486.4 | 5,212.9 | 10.7× | 1.00× |
| | C++17 TensorRT 11.5 | 3 | 819.3 | 225.45 | 3,658.9 | 3,945.5 | 39.7× | 3.72× |
| | **BorrowPHY (Safe Rust)** | **3** | **819.4** | **225.48** | **3,663.3** | **4,053.0** | **39.7×** | **3.72×** |

### 2. Multi-Stream Scaling, Wireless Parity & Nsight Systems Profiling

<p align="center">
  <img src="docs/results/throughput_scaling.svg" alt="NVIDIA A100 Stream Scaling" width="760"/>
</p>

<p align="center">
  <img src="docs/results/latency_p50_p999.svg" alt="NVIDIA A100 End-to-End Slot Latency" width="760"/>
</p>

<p align="center">
  <img src="docs/results/fp16_vs_tf32_speedup.svg" alt="NVIDIA A100 TF32 vs Strongly-Typed FP16 Half-Bandwidth DMA" width="760"/>
</p>

<p align="center">
  <img src="docs/results/snr_ber_parity.svg" alt="Wireless Accuracy Parity -5 dB to +15 dB" width="760"/>
</p>

**Key Highlights:**
- **Zero Performance Tax**: BorrowPHY achieves **39.7×–201.7× speedup over Python Sionna Eager**, **3.72×–11.14× over `@tf.function` Graph**, and matches or beats C++17 across `6 RB`, `51 RB / 20 MHz` (`137.74 Mbps` FP16), and `273 RB / 100 MHz` (`226.54 Mbps` FP16, `39.4%` lower 1-stream jitter than C++17).
- **Strongly-Typed FP16 + Half-Bandwidth Pinned DMA**: Cuts 6 RB 1-stream latency by **21.4%** (`340.7 → 267.8 µs`), brings full **20 MHz (51 RB) under the 5G NR $\mu=1$ `500 µs` deadline** (`P50 = 447.2 µs`, `P99 = 462.6 µs`), and sustains the full `4,000 slots/s` ($\mu=2$) open-loop arrival rate with `0.00%` drops.
- **Open-Loop 5G NR $\mu=1$ Real-Time Compliance**: Across 3,000 paced slots at `500 µs`, BorrowPHY FP16 achieves **0.00% deadline misses and 0.00% frame drops** (`P50 = 271.2 µs`, `P99 = 333.3 µs`, `P99.9 = 398.9 µs`, `Max = 454.9 µs < 500 µs`).
- **Wireless Accuracy Parity (`-5 dB` to `+15 dB` SNR, 3.63M bits)**: **99.9940%–99.9990% hard-bit agreement** between FP32 ONNX and BorrowPHY TensorRT (`LLR MAE = 1.72e-3 – 1.80e-3`; identical `5.438988e-3` BER at `+15 dB`).
- **NVIDIA Nsight Systems (`nsys`) FP16 DMA Verification**: `sm80_xmma_f16f16` Tensor Core kernels run **1.55× faster** (`7.39 µs` vs. `11.46 µs`), and zero-copy half-bandwidth pinned **H2D drops 1.94× (`3.10 → 1.60 µs` median)**, with **D2H = `2.24 µs` (`StdDev = 75.9 ns`)** — just **1.88%** of total GPU execution time.
- All raw CSVs, Nsight summaries (`nsys_summary.txt`, `nsys_fp16_summary.txt`), SVG charts, and LaTeX tables live in [`docs/results/`](docs/results/) and [`paper/main.tex`](paper/main.tex).

---

## Quickstart

### 1. Local CPU Verification (`mock-gpu` Mode — Zero External Crate Downloads)
```bash
# Audit unsafe TCB footprint (< 300 LOC)
python3 scripts/audit_unsafe.py

# Run Clippy, all unit tests, and all 5 compile_fail safety doctests
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Generate deterministic parity vectors & run triple-buffered benchmark
python3 sionna_model/export_neural_rx.py --mode synthetic --profile compact --out-dir sionna_model/test_vectors
cargo run --release -p borrow-phy-bench -- \
  --streams 3 --slots 5000 --numerology 2 \
  --parity-dir sionna_model/test_vectors

# Build & run apples-to-apples C++17 reference baseline + bug-injection suite
make -C crates/borrow-phy-core/cpp_baseline all
./crates/borrow-phy-core/cpp_baseline/baseline_rx_mock --streams 3 --slots 5000 --numerology 2 --profile compact
```

### 2. NVIDIA GPU / TensorRT 10 (`cuda-trt` Mode)
Run on any Linux host with **CUDA 12+ & TensorRT 10+**, or click the **Open In Colab** badge above to run on a Colab+ **A100 / L4** GPU:

```bash
# 1. Train Sionna PUSCH ResNet-2D neural receiver & export ONNX + parity vectors
python3 sionna_model/export_neural_rx.py --mode sionna --profile compact --train-steps 200 --out-dir sionna_model/artifacts

# 2. Compile TensorRT 10 FP16 engine
trtexec --onnx=sionna_model/artifacts/neural_rx.onnx \
        --saveEngine=sionna_model/artifacts/neural_rx_fp16.engine \
        --fp16 --memPoolSize=workspace:2048MiB

# 3. Build & benchmark BorrowPHY Rust (`cuda-trt`) vs C++17 (`baseline_rx_cuda`)
cargo build --release --no-default-features --features cuda-trt -p borrow-phy-bench
make -C crates/borrow-phy-core/cpp_baseline cuda

./target/release/borrow-phy-bench \
  --streams 3 --slots 10000 --numerology 2 --profile compact \
  --engine sionna_model/artifacts/neural_rx_fp16.engine \
  --parity-dir sionna_model/artifacts \
  --csv results/rust_vs_cpp_gpu_sweep.csv
```

---

## Repository Structure

```text
BorrowPHY/
├── Cargo.toml                                  # Cargo workspace root & shared lints
├── crates/
│   ├── zeph-iq/                                # Zero-copy pinned SlotPool, SpscIndexRing, F16, typestate DMA
│   ├── clasp-rx/                               # RAII TensorRT 10/11 wrapper + minimal C++17 shim (`trt_shim.cpp`)
│   ├── borrow-phy-core/                        # #![forbid(unsafe_code)] closed/open-loop pipeline, parity, C++17 baseline
│   └── borrow-phy-bench/                       # Latency percentiles, jitter, Mbps, open-loop drops, optional NVTX
├── sionna_model/
│   ├── export_neural_rx.py                     # Sionna 5G NR PUSCH ResNet-2D -> ONNX + binary parity vectors
│   ├── bench_python_sionna.py                  # Native Python Sionna Eager & @tf.function GPU baseline
│   └── eval_bler_snr.py                        # Multi-SNR (-5 dB to +15 dB) FP32-vs-TRT BER/LLR parity sweep
├── notebooks/
│   ├── BorrowPHY_Colab_GPU_Pipeline.ipynb      # Quickstart Colab+ GPU notebook (compact profile)
│   └── BorrowPHY_Colab_v3_Full_Paper_Eval.ipynb# Full paper GPU suite (3-way, 51rb/273rb, open-loop, SNR parity, nsys)
├── scripts/
│   ├── audit_unsafe.py                         # Automated unsafe-Rust TCB footprint & SAFETY-comment auditor
│   ├── run_sanitizer_study.py                  # Empirical GCC ASan/TSan bug detection & overhead study
│   └── plot_paper_figures.py                   # Publication Markdown, LaTeX, and SVG chart generator
├── paper/
│   ├── main.tex                                # Full 6-section IEEEtran LaTeX research manuscript
│   ├── references.bib                          # Curated BibTeX bibliography
│   └── Makefile                                # Reproducible pdflatex + bibtex build
├── docs/
│   ├── EXECUTION_PLAN.md                       # 16-week research roadmap & NVIDIA 6G repo integration plan
│   └── results/                                # Raw GPU/sanitizer CSVs, LaTeX tables, and SVG figures
└── .github/workflows/ci.yml                    # Automated CI (unsafe audit, clippy, compile_fail, parity, ASan/TSan)
```

---

## Citation

If you build upon BorrowPHY in academic work, please cite:

```bibtex
@software{borrowphy2026,
  title   = {BorrowPHY: Memory-Safe, Zero-Copy Rust Runtime for NVIDIA Sionna Neural Receivers},
  author  = {Kumar, Aniket},
  year    = {2026},
  url     = {https://github.com/DuhItzAniket/BorrowPHY},
  version = {0.1.0-phase1}
}
```

## Acknowledgments

Developed as part of the **NVIDIA 6G Developers Program**, building on architectural patterns from [`NVlabs/sionna`](https://github.com/NVlabs/sionna), [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework), and [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran).
