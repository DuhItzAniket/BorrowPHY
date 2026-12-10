# BorrowPHY — 16-Week End-to-End Execution Plan

**Target Venues**: USENIX ATC / IEEE ICMLCN / IEEE Wireless Communications Letters  
**Workspace**: GitHub (`DuhItzAniket/BorrowPHY`) — source code, docs, notebooks, CI  
**Artifact Storage**: Google Drive (`MyDrive/BorrowPHY/`) — trained checkpoints, `.onnx`, `.engine`, `.nsys-rep` profiles, CSV latency dumps, paper figures  
**GPU Compute**: Google Colab+ (A100 / L4 / T4) via `notebooks/BorrowPHY_Colab_GPU_Pipeline.ipynb`

---

## 1. Integration with NVIDIA 6G Developer Program Repositories

| NVIDIA Repository | Role in BorrowPHY | Concrete Integration Point |
|---|---|---|
| [`NVlabs/sionna`](https://github.com/NVlabs/sionna) | Offline 5G NR PUSCH neural receiver training, 3GPP CDL-C/TDL channel simulation, and BLER/BER ground-truth evaluation | `sionna_model/export_neural_rx.py` adopts Sionna's `OFDMResourceGrid`, `CDL`, `QAMSource`, and `LDPC5GDecoder` for SNR sweeps (`-5 dB` to `+15 dB`) and stacked real/imag ONNX export (`[B, 2*N_rx, N_sym, N_sc]`). |
| [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework) | Reference architecture for AI-RAN / PHY-layer dataflow, real-time slot timing budgets (`μ=1` 500 µs, `μ=2` 250 µs), and GPU pipeline orchestration | Aligns `borrow-phy-core`'s triple-buffered multi-stream lifecycle and `borrow-phy-bench`'s real-time deadline miss & frame-drop metrics with Aerial AI-RAN PHY requirements. |
| [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) | Industry C++/CUDA PHY-layer reference patterns (cuPHY pinned memory, CUDA stream/event pipelining, Nsight Systems NVTX conventions) | Guides `crates/borrow-phy-core/cpp_baseline/` for apples-to-apples C++ TensorRT baseline comparison and NVTX timeline alignment in Phase 4. |

---

## 2. Storage & Compute Workflow (GitHub + Google Drive + Colab+)

- **GitHub (`DuhItzAniket/BorrowPHY`)**:
  - All Rust crates (`zeph-iq`, `clasp-rx`, `borrow-phy-core`, `borrow-phy-bench`)
  - Python training/export scripts (`sionna_model/export_neural_rx.py`)
  - Small synthetic parity vectors (`sionna_model/test_vectors/`, ~32 KB) for CI
  - Colab+ notebooks (`notebooks/`) and paper evaluation scripts
- **Google Drive (`MyDrive/BorrowPHY/`)**:
  - `models/` — Trained Keras/Sionna weights, `neural_rx.onnx`, `neural_rx_fp16.engine`, `neural_rx_int8.engine`
  - `datasets/` — Multi-SNR CDL-C test vectors (`snr_-5dB.bin` .. `snr_+15dB.bin`)
  - `profiles/` — NVIDIA Nsight Systems `.nsys-rep` / `.sqlite` captures
  - `results/` — Benchmark CSVs across 1, 2, 3, 4, 8 streams (Rust vs C++ vs Python Sionna)
- **Google Colab+ (GPU Runtime)**:
  - Open `notebooks/BorrowPHY_Colab_GPU_Pipeline.ipynb` on an **A100 or L4** runtime.
  - Mounts Google Drive, pulls latest `DuhItzAniket/BorrowPHY`, runs Sionna training + `trtexec` + `cargo run --features cuda-trt`, and archives all heavy artifacts to Drive.

---

## 3. Phase-by-Phase Execution Roadmap (16 Weeks)

### Phase 1 (Completed — Foundation & Architecture)
- [x] Full Cargo workspace (`zeph-iq`, `clasp-rx`, `borrow-phy-core`, `borrow-phy-bench`) with `mock-gpu` and `cuda-trt` features.
- [x] Typestate buffer pool (`PinnedSlot`, `InFlightSlot`, `CompletedSlot`) + lock-free SPSC ring buffer (`SpscIndexRing`) + 4 `compile_fail` doctests.
- [x] RAII TensorRT 10 wrapper (`NeuralRxEngine`, `ExecutionContext`) + C++17 shim (`cpp/trt_shim.cpp`) + strict load-time shape/dtype validation.
- [x] `#![forbid(unsafe_code)]` triple-buffered multi-stream pipeline + latency/jitter/throughput benchmark harness.
- [x] `sionna_model/export_neural_rx.py` + automated numerical parity verification (`MAE = 3.99e-8`, `0%` sign mismatch).

### Phase 2 (Weeks 2–4 — Full Sionna CDL-C Training & GPU FP16/INT8 Engine Validation on Colab+)
- [ ] Run `notebooks/BorrowPHY_Colab_GPU_Pipeline.ipynb` on Colab+ A100/L4.
- [ ] Train ResNet-2D neural receiver on 3GPP CDL-C channels (14 OFDM symbols × 72 and 612 subcarriers) using `NVlabs/sionna`.
- [ ] Export ONNX via `tf2onnx`, compile FP16 & INT8 TensorRT 10 `.engine` files via `trtexec`, save to Google Drive.
- [ ] Validate `cargo test --no-default-features --features cuda-trt` and numerical parity (`MAE < 1e-3`, identical BER/BLER across `-5 dB` to `+15 dB` SNR).

### Phase 3 (Weeks 5–8 — Zero-Copy Optimization, Miri Verification & Nsight Systems Profiling)
- [ ] Run `cargo +nightly miri test --features mock-gpu` to formally verify zero Undefined Behavior in `zeph-iq` and `clasp-rx` FFI abstractions.
- [ ] Profile `borrow-phy-bench --features cuda-trt,nvtx` under `nsys profile` on Colab+/RTX GPU to verify H2D / TensorRT `enqueueV3` / D2H overlap across 3+ streams with zero CPU stalls.
- [ ] Add FP16 (`half` / raw `u16` IEEE-754) pinned host ingestion path to halve PCIe DMA bandwidth.

### Phase 4 (Weeks 9–12 — C++ Reference Baseline & Safety/Performance Evaluation)
- [ ] Implement `crates/borrow-phy-core/cpp_baseline/baseline_rx.cpp` matching the exact specification in `cpp_baseline/README.md`.
- [ ] Run head-to-head sustained load sweeps across `1, 2, 3, 4, 8` concurrent CUDA streams (Python Sionna vs C++ TensorRT vs BorrowPHY Rust).
- [ ] Execute intentional bug-injection study (3 memory/stream bugs): BorrowPHY compile-time rejection vs C++ ASan/TSan/Compute-Sanitizer overhead and detection gaps.
- [ ] Collect latency CDFs (P50, P99, P99.9), tail jitter, frame-drop rates under overload, and `unsafe` LOC audit.

### Phase 5 (Weeks 13–16 — Paper Writing & Artifact Evaluation Package)
- [ ] Generate publication-grade plots (latency CDFs, stream scaling, SNR-vs-BLER parity, Nsight timeline comparison, `unsafe` TCB breakdown).
- [ ] Draft 6-section manuscript (Introduction, Background, Safe Runtime Architecture, Implementation, Evaluation, Conclusion).
- [ ] Package reproducible artifact evaluation scripts and publish crates / GitHub release.
