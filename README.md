<p align="center">
  <img src="assets/borrowphy_banner.svg" alt="BorrowPHY — Memory-Safe, Zero-Copy Rust Runtime for 6G Neural Receivers" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/BorrowPHY/actions/workflows/ci.yml"><img src="https://github.com/DuhItzAniket/BorrowPHY/actions/workflows/ci.yml/badge.svg" alt="BorrowPHY CI"/></a>
  <a href="https://github.com/DuhItzAniket/BorrowPHY/releases/latest"><img src="https://img.shields.io/github/v/release/DuhItzAniket/BorrowPHY?color=0284C7" alt="Latest Release"/></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.75%2B%20(2021)-000000?logo=rust&logoColor=white" alt="Rust 2021"/></a>
  <a href="https://developer.nvidia.com/tensorrt"><img src="https://img.shields.io/badge/NVIDIA-CUDA%2012%2B%20%C2%B7%20TensorRT%2010%2F11-76B900?logo=nvidia&logoColor=white" alt="CUDA & TensorRT"/></a>
  <a href="#unsafe-rust-tcb-audit"><img src="https://img.shields.io/badge/unsafe%20TCB-128%20LOC%20(4.40%25)-10B981" alt="Unsafe TCB 4.40%"/></a>
  <a href="https://github.com/DuhItzAniket/TESSERON"><img src="https://img.shields.io/badge/Ecosystem-TESSERON%206G%20AI--RAN-A855F7" alt="TESSERON 6G AI-RAN"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="Apache 2.0"/></a>
  <a href="https://colab.research.google.com/github/DuhItzAniket/BorrowPHY/blob/main/notebooks/BorrowPHY_Colab_v4_FP16_and_CDLC_BLER.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#typestate-buffer-ownership-zeph-iq">Typestate Safety</a> ·
  <a href="#nvidia-a100-gpu-evaluation">A100 Benchmarks</a> ·
  <a href="#tesseron-6g-ai-ran-ecosystem">TESSERON Ecosystem</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

---

## Overview

Neural receivers trained in **NVIDIA Sionna** jointly replace classical channel estimation, linear MMSE equalization, and soft QAM demapping with a single 2D residual convolutional network, delivering substantial coding gains in high-mobility 5G/6G fading channels. Deploying these neural receivers into real-time base stations, however, traditionally requires rewriting baseband I/Q ingestion, page-locked DMA ring buffers, asynchronous CUDA stream orchestration, and TensorRT execution in memory-unsafe C++ — where a single use-after-free, premature host read, or asynchronous H2D DMA data race can silently corrupt adjacent user payloads or crash the radio unit.

**BorrowPHY** is a memory-safe, zero-copy Rust physical-layer (L1) runtime developed within the **NVIDIA 6G Developer Program**. It wraps **NVIDIA CUDA 12+** and **TensorRT 10/11 (`enqueueV3`)** behind Rust's affine typestate system and borrow checker to provide:

- **Compile-Time GPU/Host Memory Safety**: Eliminates asynchronous H2D write races, premature LLR reads, double-stream submissions, and buffer/engine use-after-free at compile time (**5/5** verified via CI `compile_fail` doctests).
- **Zero-Copy Half-Bandwidth FP16 & FP32 DMA**: Supports both 4-byte `f32` and 2-byte IEEE 754 `F16` (`SampleDtype::F16`) page-locked pinned memory bound directly to strongly-typed TensorRT 11 FP16 engines (`--stronglyTyped`).
- **Zero Steady-State Allocations & Zero Mutex Locks**: Backed by a 100% safe, cache-line-aligned (`#[repr(align(64))]`) lock-free `SpscIndexRing` and zero external Rust crate dependencies.
- **Dual Execution Backends**: `--features mock-gpu` (default, CPU-only CI) and `--features cuda-trt` (real NVIDIA GPU + CUDA 12+ + TensorRT 10/11).
- **L1 Foundation of [TESSERON](https://github.com/DuhItzAniket/TESSERON)**: BorrowPHY's affine DMA pool and TensorRT FP16 execution model directly evolved into **`Kymara`** (`crates/kymara-phy`), the Class-A Neural PHY engine inside the unified **TESSERON** sub-250 µs 6G AI-RAN stack.

---

## Key Results at a Glance (NVIDIA A100 + TensorRT 11.5)

| Metric | Verified Result |
|---|---|
| **Speedup over Python Sionna** | **39.9×–201.7×** over Eager · **3.74×–11.42×** over `@tf.function` Graph (6 RB / 20 MHz / 100 MHz) |
| **Rust vs. C++17 Performance Parity** | Matches or beats C++17 TensorRT across all bandwidths (**226.54 Mbps** on 100 MHz; **39.4%** lower 1-stream jitter) |
| **5G NR $\mu=2$ (`250 µs`) Real-Time Open-Loop** | **`128.1 µs` P50 · `154.3 µs` P99.9 · `183.5 µs` Max < `250 µs`** · **0.000% misses & drops** (`4,000.7 slots/s`) |
| **3GPP CDL-C (`30 m/s`) + 5G NR LDPC Coded BLER** | **`> 4 dB` coding gain** over classical LS+LMMSE · **100.00% identical coded BLER** to Sionna FP32 (`99.96%` LLR agreement) |
| **Nsight Systems Half-Bandwidth FP16 DMA** | **`1.60 µs` H2D** (1.94× faster) & **`2.24 µs` D2H** median (**1.88%** of GPU time) · `sm80_xmma_f16f16` **1.55×** faster |
| **Compile-Time Safety & Audited TCB** | **5/5 baseband bugs rejected at compile time** (`0%` cost vs. 2.79×–9.17× ASan/TSan) · **128 unsafe LOC (`4.40%`)** · **0 unsafe** in core |

---

## System Architecture

<p align="center">
  <img src="assets/borrowphy_architecture.svg" alt="BorrowPHY Four-Crate Architecture and TESSERON 6G AI-RAN Lineage" width="100%"/>
</p>

| # | Crate / Module | Safety Boundary | Core Responsibility |
| :-: | :--- | :--- | :--- |
| **1** | [`crates/zeph-iq`](crates/zeph-iq) | `#![deny(unsafe_code)]` outside `ffi.rs` (`92` unsafe LOC) | Page-locked host + device `SlotPool` (`F32` / half-bandwidth `F16`), cache-line-aligned lock-free `SpscIndexRing`, non-blocking `CudaStream`/`CudaEvent`, and affine typestate handles (`PinnedSlot`, `InFlightSlot`, `CompletedSlot`). |
| **2** | [`crates/clasp-rx`](crates/clasp-rx) | `#![deny(unsafe_code)]` outside `ffi.rs` (`30` unsafe LOC) | Minimal 140-LOC C++17 C-ABI shim (`cpp/trt_shim.cpp`) bridging TensorRT 10/11 (`IRuntime`, `ICudaEngine`, `IExecutionContext`), strict load-time & enqueue-time schema validation (name, rank, dims, direction, dtype), and zero-copy `enqueueV3`. |
| **3** | [`crates/borrow-phy-core`](crates/borrow-phy-core) | **`#![forbid(unsafe_code)]`** (`0` unsafe LOC) | `TripleBufferedPipeline<'pool, 'engine>` supporting closed-loop saturation and open-loop real-time RAN pacing (scheduled-arrival accounting, non-blocking `cudaEventQuery` harvest), LLR parity verifier, and apples-to-apples C++17 baseline + bug-injection suite. |
| **4** | [`crates/borrow-phy-bench`](crates/borrow-phy-bench) | Optional `nvtx` only (`6` unsafe LOC) | Exact-percentile `LatencyHistogram` (`P50`, `P90`, `P99`, `P99.9`, `Max`, tail jitter), coded Mbps, deadline-miss & drop-rate reporting, parity checks, CSV export, and optional NVTX markers for NVIDIA Nsight Systems. |
| **5** | [`sionna_model/`](sionna_model) | Python / NVIDIA Sionna 2.x | 5G NR PUSCH ResNet-2D & BatchNorm-folded DeepRx training, FP32/FP16 ONNX export (`--stronglyTyped`), Python Eager/`@tf.function` GPU baselines, and 3GPP TR 38.901 CDL-C (`30 m/s`) + 5G NR LDPC (`R=0.5`) coded BLER evaluation. |

---

## Typestate Buffer Ownership (`zeph-iq`)

BorrowPHY encodes asynchronous CUDA DMA transfers and event synchronization directly into Rust's affine type system. Every state transition consumes the previous buffer handle **by value** (`!Copy`, `!Clone`), making host/GPU data races and temporal use-after-free unrepresentable in safe Rust:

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

Verified automatically by [`scripts/run_sanitizer_study.py`](scripts/run_sanitizer_study.py) against all 5 baseband memory/stream hazards in [`bug_injection.cpp`](crates/borrow-phy-core/cpp_baseline/bug_injection.cpp) — all 5 compile cleanly under `g++ -std=c++17 -O3 -Wall -Wextra -Werror`:

| # | Baseband Hazard | BorrowPHY (Safe Rust) | C++17 (`-O3 -Werror`) | C++17 + ASan (`2.79×` slower) | C++17 + TSan (`9.17×` slower) |
|---:|---|---|---|---|---|
| 1 | Concurrent H2D write race | **Rejected (`E0382`)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime*) |
| 2 | `SlotPool` use-after-free | **Rejected (`E0505`)** | MISSED (Silent) | Caught (Runtime) | Caught (Runtime) |
| 3 | Premature LLR read race | **Rejected (`E0599`)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime*) |
| 4 | Double-stream submit race | **Rejected (`E0382`)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime*) |
| 5 | `ICudaEngine` use-after-free | **Rejected (`E0505`)** | Crash (`SIGSEGV`) | Caught (Runtime) | Caught (Runtime) |

*\*TSan instruments CPU threads only; hardware PCIe DMA controllers operate outside CPU thread instrumentation and bypass both ASan and TSan on real GPUs.*

---

## `unsafe`-Rust TCB Audit

All raw CUDA runtime and TensorRT 10/11 FFI calls are isolated exclusively inside private `ffi.rs` modules with mandatory `// SAFETY:` invariants (`clippy::undocumented_unsafe_blocks = "deny"`). Verified automatically on every CI run by [`scripts/audit_unsafe.py`](scripts/audit_unsafe.py):

| Crate | Code LOC | `unsafe` LOC | `unsafe` Blocks | `unsafe` % | Enforcement Policy |
|---|---:|---:|---:|---:|---|
| `zeph-iq` | 1,098 | 92 | 44 | 8.38% | `#![deny(unsafe_code)]` outside `ffi.rs` |
| `clasp-rx` | 774 | 30 | 13 | 3.88% | `#![deny(unsafe_code)]` outside `ffi.rs` |
| `borrow-phy-core` | 504 | **0** | **0** | **0.00%** | `#![forbid(unsafe_code)]` |
| `borrow-phy-bench` | 530 | 6 | 2 | 1.13% | Optional `nvtx` profiler markers only |
| **TOTAL** | **2,906** | **128** | **59** | **4.40%** | **Budget: `< 300` LOC (PASS)** |

---

## NVIDIA A100 GPU Evaluation

Measured on an **NVIDIA A100 (`sm_80`) GPU** with **CUDA 12+ and TensorRT 11.5** across three 5G NR PUSCH bandwidth profiles (`compact` 6 RB, `51rb` 20 MHz, and `273rb` 100 MHz wideband). All raw CSVs and Nsight logs are archived in [`docs/results/`](docs/results/).

<p align="center">
  <img src="docs/results/three_way_speedup.svg" alt="BorrowPHY 3-Way A100 Throughput Scaling Across 5G NR Bandwidths" width="780"/>
</p>

### 1. Three-Way Comparison Across 5G NR Bandwidths (Python Sionna vs. C++17 vs. BorrowPHY Rust)

| 5G NR Profile | Runtime | Streams | Throughput (slots/s) | Coded Mbps | P50 (µs) | P99.9 (µs) | Speedup vs. Eager | vs. Graph |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **6 RB Compact** (2 RX, 16-QAM) | Python Sionna (Eager) | 1 | 21.3 | 0.09 | 46,851.8 | 52,739.3 | 1.0× | 0.06× |
| | Python Sionna (`@tf.function`) | 1 | 384.7 | 1.55 | 2,586.6 | 3,714.7 | 18.1× | 1.00× |
| | C++17 TensorRT 11.5 (FP16) | 2 | 4,367.7 | 17.61 | 453.3 | 714.2 | 205.5× | 11.35× |
| | **BorrowPHY Safe Rust (FP16)** | **2** | **4,285.8** | **17.28** | **463.3** | **696.6** | **201.7×** | **11.14×** |
| **51 RB / 20 MHz** (4 RX, 16-QAM) | Python Sionna (Eager) | 1 | 21.6 | 0.74 | 45,955.0 | 48,693.5 | 1.0× | 0.06× |
| | Python Sionna (`@tf.function`) | 1 | 351.8 | 12.06 | 2,797.7 | 4,112.4 | 16.3× | 1.00× |
| | C++17 TensorRT 11.5 (FP16) | 4 | 4,084.3 | 139.98 | 975.0 | 1,080.2 | 188.8× | 11.61× |
| | **BorrowPHY Safe Rust (FP16)** | **4** | **4,019.1** | **137.74** | **978.1** | **1,484.3** | **185.8×** | **11.42×** |
| **273 RB / 100 MHz** (4 RX, 64-QAM) | Python Sionna (Eager) | 1 | 20.6 | 5.68 | 48,190.6 | 52,310.5 | 1.0× | 0.09× |
| | Python Sionna (`@tf.function`) | 1 | 220.1 | 60.56 | 4,486.4 | 5,212.9 | 10.7× | 1.00× |
| | C++17 TensorRT 11.5 (FP16) | 3 | 822.8 | 226.43 | 3,641.2 | 3,879.8 | 39.9× | 3.74× |
| | **BorrowPHY Safe Rust (FP16)** | **3** | **823.3** | **226.54** | **3,639.1** | **3,911.1** | **39.9×** | **3.74×** |

### 2. Strongly-Typed FP16 Half-Bandwidth DMA & Nsight Systems Profiling

<p align="center">
  <img src="docs/results/fp16_vs_tf32_speedup.svg" alt="NVIDIA A100 TF32 vs Strongly-Typed FP16 Half-Bandwidth DMA" width="760"/>
</p>

| Nsight Systems (`nsys`) Metric (350 slots, 3 streams, 6 RB) | TF32 / FP32 I/O | Strongly-Typed FP16 | Improvement |
|---|---:|---:|---:|
| Primary GEMM Kernel (avg) | `11.46 µs` (`tf32`) | **`7.39 µs`** (`sm80_xmma_f16f16`) | **1.55× faster** |
| Total GPU Compute / Slot | `287.7 µs` | **`213.1 µs`** | **-25.9%** |
| H2D Pinned PCIe DMA (median) | `3.10 µs` (16 KB) | **`1.60 µs`** (8 KB) | **1.94× faster** |
| D2H Pinned PCIe DMA (median) | `2.66 µs` (16 KB) | **`2.24 µs`** (8 KB) | **-15.8%** |
| Total DMA % of GPU Time | `2.13%` | **`1.88%`** | Zero staging copies |

- **5G NR $\mu=1$ (`500 µs`) Full 20 MHz Compliance**: On `51rb` (20 MHz, 1 stream), FP16 cuts P50 latency from `509.7 µs` down to **`447.2 µs`** (`P99 = 462.6 µs < 500 µs`).
- **5G NR $\mu=2$ (`250 µs`) Real-Time Open-Loop Breakthrough**: Folding `BatchNorm2d` into `Conv2D` inside the strongly-typed FP16 DeepRx engine sustains **3,000 open-loop paced $\mu=2$ slots (`4,000.65 slots/s`)** with **0.000% deadline misses and 0.000% drops** (`Min = 119.6 µs`, **`P50 = 128.1 µs`**, `P99 = 135.3 µs`, `P99.9 = 154.3 µs`, **`Max = 183.5 µs < 250 µs`**, **`26.3 µs` tail jitter**).

### 3. Real 3GPP CDL-C (`30 m/s`) + 5G NR LDPC Coded BLER & Multi-Stream Scaling

<p align="center">
  <img src="docs/results/cdlc_ldpc_bler.svg" alt="3GPP CDL-C 30 m/s + 5G NR LDPC Coded BLER" width="760"/>
</p>

- Evaluated over **3GPP TR 38.901 CDL-C** (`3.5 GHz`, `300 ns`, **`30 m/s = 108 km/h`**, 16-QAM, 5G NR LDPC `R = 0.5`, 200 blocks/point): DeepRx achieves **`> 4 dB` coding gain** over classical LS+LMMSE (eliminating LMMSE's Doppler error floor) and **BorrowPHY TensorRT 11.5 FP16 matches Sionna FP32's coded BLER identically to 4 decimal places across every SNR point** (`99.958%–99.974%` raw soft-LLR agreement).

<p align="center">
  <img src="docs/results/latency_p50_p999.svg" alt="NVIDIA A100 End-to-End Slot Latency" width="760"/>
</p>

---

## TESSERON 6G AI-RAN Ecosystem

**BorrowPHY** is one of four standalone memory-safe Rust systems prototypes that have now been unified into **[TESSERON](https://github.com/DuhItzAniket/TESSERON)** (`v1.0.0`) — a complete **sub-250 µs Spatial-to-Semantic 6G AI-RAN stack** built for the **NVIDIA 6G Developer Program** (`NVIDIA AI Aerial`, `Sionna 2.2.1`, `TensorRT FP16`, `Wasmtime 27 Cranelift AOT`, and `QUIC RFC 9221`).

In **TESSERON**, BorrowPHY's affine typestate DMA pool (`HostPinned → DeviceInFlight → Completed`), 5 `compile_fail` proofs, and TensorRT FP16 neural receiver execution model evolved directly into **`Kymara`** (`crates/kymara-phy`), which pairs with five sibling engines to close the entire **`Sense → Calibrate → Control → Decode → Route`** loop in **`184.82 µs` P50** (inside a single `250 µs` $\mu=2$ slot) with **`0` real-time heap allocations**, **`91.94%` Split-ResNet-18 NLoS accuracy** under 28 GHz Fresnel blockage, and **`0 / 802,048` dropped slots** across live RCU model hot-swaps.

| Standalone Repository | TESSERON Engine | Layer / Role | Key Capabilities & Verified Results |
| :--- | :--- | :--- | :--- |
| **[BorrowPHY](https://github.com/DuhItzAniket/BorrowPHY)** *(this repo)* | **`Kymara`** (`kymara-phy`) | **L1 Neural PHY** | Affine typestate zero-copy CUDA/TensorRT 11 FP16 neural receiver (`128.1 µs` P50 standalone; evolved in TESSERON with CUDA-Graph multi-profile bank, `128 KiB` RBIR LUT & 16-process HARQ-IR at `164.46 µs` P50). |
| **[GlintSDF](https://github.com/DuhItzAniket/GlintSDF)** | **`Kovara`** (`kovara-sdf`) | **6G ISAC Sensing** | Lock-free 2D/3D Range-Doppler DSP, `NeuralMTI` clutter notch, $O(1)$ CA-CFAR, Gauss-Newton multi-target tracking & Sionna RT (`0.28 µs` wait-free ingress tap & 3D Fresnel Time-to-Blockage predictor in TESSERON). |
| **[Ferricage](https://github.com/DuhItzAniket/Ferricage)** | **`Apsidal`** (`apsidal-du`) | **O-RAN DU AI dApps** | Deterministic Rust + Wasmtime AOT SIMD128 sandbox for sub-millisecond O-RAN DU real-time control (`0.85 µs` P50 reflex grant, `174 ns` zero-alloc standby spare-instance fault containment in TESSERON). |
| **[PithRoute](https://github.com/DuhItzAniket/PithRoute)** | **`Oktara`** (`oktara-upf`) | **Semantic 6G UPF** | Zero-copy channel-adaptive semantic tensor pruner, BatchNorm mean-shift compensator (`54.23×` lower deep-fade MSE) & QUIC RFC 9221 datagram routing (`19.25 µs` P50, `0.44 ms` frame P99 in TESSERON). |
| **[TESSERON](https://github.com/DuhItzAniket/TESSERON)** | **`Zevrik`** + **`Collima`** + All 4 | **Unified 6G AI-RAN Stack** | Adds `64 B` atomic seqlock + NVIDIA Aerial E3 `v1.1.0` `/dev/shm` substrate (`Zevrik`) and Sionna RT `2.2.1` DTIL EM calibrator + zero-drop RCU `.engine`/`.cwasm` hot-swapper (`Collima`). |

---

## Quickstart

### 1. Local CPU Verification (`mock-gpu` Mode — Zero External Crate Downloads)
```bash
# Audit unsafe-Rust TCB footprint (< 300 LOC)
python3 scripts/audit_unsafe.py

# Run Clippy, all 11 unit tests, and all 5 compile_fail safety doctests
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Generate deterministic parity vectors & run triple-buffered FP32 + FP16 benchmarks
python3 sionna_model/export_neural_rx.py --mode synthetic --profile compact --out-dir sionna_model/test_vectors
cargo run --release -p borrow-phy-bench -- \
  --streams 3 --slots 5000 --numerology 2 \
  --parity-dir sionna_model/test_vectors
cargo run --release -p borrow-phy-bench -- \
  --streams 3 --slots 2000 --numerology 2 --dtype f16 --open-loop-us 250

# Build & run apples-to-apples C++17 reference baseline + bug-injection suite
make -C crates/borrow-phy-core/cpp_baseline all
./crates/borrow-phy-core/cpp_baseline/baseline_rx_mock --streams 3 --slots 5000 --numerology 2 --profile compact
```

### 2. NVIDIA GPU / TensorRT 10 & 11 (`cuda-trt` Mode)
Run on any Linux host with **CUDA 12+ & TensorRT 10/11**, or launch the Colab+ A100/L4 notebooks (`v4` FP16 & CDL-C BLER or `v3` 3-Way Sweep):

```bash
# 1. Train & export strongly-typed FP16 3GPP CDL-C DeepRx ONNX + TensorRT 11 engine
python3 sionna_model/eval_cdlc_ldpc_bler.py \
  --train-steps 250 --eval-blocks 200 \
  --out-dir sionna_model/artifacts_cdlc

# Or compile any natively typed FP16 ONNX model via TensorRT 11 trtexec:
trtexec \
  --onnx=sionna_model/artifacts_cdlc/cdlc_rx_fp16.onnx \
  --saveEngine=sionna_model/artifacts_cdlc/cdlc_rx_fp16.engine \
  --stronglyTyped --memPoolSize=workspace:2048MiB

# 2. Build BorrowPHY Rust (`cuda-trt`) & C++17 baseline (`baseline_rx_cuda`)
cargo build --release --no-default-features --features cuda-trt -p borrow-phy-bench
make -C crates/borrow-phy-core/cpp_baseline cuda

# 3. Run real-time open-loop 5G NR mu=2 (250 us) half-bandwidth FP16 benchmark
./target/release/borrow-phy-bench \
  --streams 3 --slots 3000 --numerology 2 --profile compact --dtype f16 \
  --open-loop-us 250 \
  --engine sionna_model/artifacts_cdlc/cdlc_rx_fp16.engine
```

---

## Repository Structure

```text
BorrowPHY/
├── Cargo.toml                                      # Cargo workspace root (Edition 2021, zero external crates)
├── assets/
│   ├── borrowphy_banner.svg                        # Project header banner (NVIDIA Green / Black / White)
│   └── borrowphy_architecture.svg                  # Four-crate architecture & TESSERON 6G lineage schematic
├── crates/
│   ├── zeph-iq/                                    # Zero-copy pinned SlotPool, SpscIndexRing, F16, typestate DMA
│   ├── clasp-rx/                                   # RAII TensorRT 10/11 wrapper + minimal C++17 shim (`trt_shim.cpp`)
│   ├── borrow-phy-core/                            # #![forbid(unsafe_code)] closed/open-loop pipeline, parity, C++17 baseline
│   └── borrow-phy-bench/                           # Exact latency percentiles, jitter, Mbps, open-loop drops, optional NVTX
├── sionna_model/
│   ├── export_neural_rx.py                         # Sionna 5G NR PUSCH ResNet-2D -> FP32/FP16 ONNX + parity vectors
│   ├── bench_python_sionna.py                      # Native Python Sionna Eager & @tf.function GPU baseline
│   ├── eval_bler_snr.py                            # Multi-SNR (-5 dB to +15 dB) FP32-vs-TRT parity sweep
│   └── eval_cdlc_ldpc_bler.py                      # 3GPP CDL-C (30 m/s) + 5G NR LDPC coded BLER & BatchNorm-FP16 export
├── notebooks/
│   ├── BorrowPHY_Colab_GPU_Pipeline.ipynb          # Quickstart Colab+ GPU notebook (compact profile)
│   ├── BorrowPHY_Colab_v3_Full_Paper_Eval.ipynb    # Full 3-way A100 suite (6/51/273 RB, open-loop, SNR parity, nsys)
│   └── BorrowPHY_Colab_v4_FP16_and_CDLC_BLER.ipynb # Strongly-typed FP16 DMA, Nsight FP16, mu=2 compliance & CDL-C BLER
├── scripts/
│   ├── audit_unsafe.py                             # Automated unsafe-Rust TCB footprint & SAFETY-comment auditor
│   ├── run_sanitizer_study.py                      # Empirical GCC ASan/TSan bug detection & overhead study
│   └── plot_paper_figures.py                       # SVG chart (dark + print) & LaTeX table generator
├── docs/
│   ├── EXECUTION_PLAN.md                           # Architecture & milestone execution plan
│   └── results/                                    # All raw A100 CSVs, Nsight summaries, SVGs & LaTeX tables
├── paper/                                          # Technical report LaTeX source, vector figures & compiled PDF
└── .github/workflows/ci.yml                        # CI (unsafe audit, clippy, compile_fail, FP32/FP16 parity, C++17)
```

---

## Citation

If you use BorrowPHY in your work, you may cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{kumar2026borrowphy,
  title   = {BorrowPHY: Memory-Safe, Zero-Copy Rust Runtime for NVIDIA Sionna 6G Neural Receivers via TensorRT},
  author  = {Kumar, Aniket},
  year    = {2026},
  url     = {https://github.com/DuhItzAniket/BorrowPHY},
  version = {2.1.0}
}
```

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). Developed within the **NVIDIA 6G Developer Program**, building on architectural patterns from [`NVlabs/sionna`](https://github.com/NVlabs/sionna), [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework), and [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran).
