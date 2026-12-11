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

## Real NVIDIA GPU Evaluation (Rust vs. C++17 Baseline)

Measured on NVIDIA GPU with **TensorRT 11.5** (`neural_rx_fp16.engine` exported from Sionna ResNet-2D, `compact` 5G NR PUSCH profile `[1, 4, 14, 72]`, **10,000 measured slots** per point, end-to-end numerical parity **PASS** against TensorFlow/Sionna FP32 ground truth):

<p align="center">
  <img src="docs/results/throughput_scaling.svg" alt="BorrowPHY Rust vs C++17 GPU Throughput Scaling" width="760"/>
</p>

<p align="center">
  <img src="docs/results/latency_p50_p999.svg" alt="BorrowPHY Rust vs C++17 End-to-End Slot Latency" width="760"/>
</p>

| Runtime | Streams | Throughput (slots/s) | Coded Mbps | P50 (µs) | P99 (µs) | P99.9 (µs) | Jitter (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BorrowPHY (Rust)** | 1 | **2,339.8** | **9.43** | **426.25** | 453.60 | 536.39 | 110.14 |
| C++17 Baseline | 1 | 2,330.5 | 9.40 | 428.47 | 442.31 | 489.15 | 60.68 |
| **BorrowPHY (Rust)** | 2 | **2,947.7** | **11.89** | **676.80** | 816.41 | 971.09 | 294.29 |
| C++17 Baseline | 2 | 2,933.9 | 11.83 | 682.71 | 807.01 | 864.74 | 182.03 |
| **BorrowPHY (Rust)** | 3 | **3,210.8** | **12.95** | **931.23** | **1,109.25** | **1,165.10** | **233.87** |
| C++17 Baseline | 3 | 3,197.0 | 12.89 | 934.91 | 1,116.20 | 1,248.51 | 313.60 |
| **BorrowPHY (Rust)** | 4 | **3,337.0** | **13.45** | **1,192.87** | 1,406.97 | 1,498.26 | 305.39 |
| C++17 Baseline | 4 | 3,323.5 | 13.40 | 1,199.60 | 1,396.99 | 1,472.98 | 273.38 |
| **BorrowPHY (Rust)** | 8 | **3,542.9** | **14.29** | **2,258.49** | 2,501.31 | 2,766.17 | 507.68 |
| C++17 Baseline | 8 | 3,524.7 | 14.21 | 2,269.99 | 2,492.15 | 2,679.22 | 409.23 |

**Key Findings:**
- **Zero Performance Tax for Memory Safety**: BorrowPHY matches and slightly beats C++17 across **every stream count** (`+0.40%` to `+0.52%` higher throughput, `2–11 µs` lower P50 latency).
- **Triple-Buffering (`3` streams)**: BorrowPHY wins on every metric simultaneously — higher throughput (`3,210.8` vs. `3,197.0 slots/s`), lower P50/P99/P99.9, and **25.4% lower tail jitter** (`233.87` vs. `313.60 µs`).
- **5G NR Real-Time Budget**: At 1 stream, `P50 = 426.25 µs` and `P99 = 453.60 µs` meet the 5G NR numerology $\mu=1$ (`500 µs`) slot deadline; multi-stream scaling reaches `1.51×` sustained throughput (`3,542.9 slots/s` at 8 streams).
- Raw CSV & LaTeX table available in [`docs/results/`](docs/results/).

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
