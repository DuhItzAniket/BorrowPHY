# BorrowPHY

**Memory-Safe, Zero-Copy Rust Runtime for NVIDIA Sionna Neural Receivers via TensorRT**

> Academic research prototype targeting USENIX ATC / IEEE ICMLCN / IEEE Wireless Communications Letters (Research Blueprint 2 — NVIDIA 6G Developers Program).

## Architecture

```text
  [Radio / Sionna I/Q]
           │  zero-copy write into page-locked host memory
           ▼
   crates/zeph-iq (ZephIQ)
     ├── SlotPool + lock-free SpscIndexRing (0 heap allocs on hot path)
     ├── PinnedSlot<'pool> ──.submit_h2d()──► InFlightSlot<'pool> ──.synchronize()──► CompletedSlot<'pool>
     └── Isolated `ffi` module (CUDA runtime DMA / streams / events + mock-gpu backend)
           │  zero-copy DeviceSlotBindings (no intermediate copies)
           ▼
   crates/clasp-rx (ClaspRX)
     ├── NeuralRxEngine (strict load-time tensor shape/dtype/direction validation)
     ├── ExecutionContext<'engine>::enqueue_slot() -> TensorRT 10 enqueueV3
     └── Minimal C++17 TensorRT shim (`cpp/trt_shim.cpp`) + mock-gpu backend
           │  100% safe Rust (#![forbid(unsafe_code)])
           ▼
   crates/borrow-phy-core
     ├── TripleBufferedPipeline (ingest N+1, infer N, D2H N-1 across concurrent CUDA streams)
     └── parity.rs (automated MAE / MaxAE / RMSE / sign-parity check against Sionna ground truth)
           │
           ▼
   crates/borrow-phy-bench
     └── Latency percentiles (P50/P90/P99/P99.9), tail jitter, Mbps, deadline misses, optional NVTX
```

## Compile-Time Memory & Stream Safety Guarantees

1. **Zero `unsafe` outside FFI boundaries**: `borrow-phy-core` and `borrow-phy-bench` use `#![forbid(unsafe_code)]`. All `unsafe` FFI calls are isolated strictly inside `crates/zeph-iq/src/ffi.rs` and `crates/clasp-rx/src/ffi.rs`, with explicit `// SAFETY:` invariants on every block.
2. **Typestate-enforced DMA exclusivity**: `PinnedSlot::submit_h2d(self, &stream)` consumes host write access by value; attempting to mutate an in-flight buffer or read LLRs before `.synchronize()` fails at compile time (verified via `compile_fail` doctests).
3. **Lifetime-enforced pool & engine liveness**: `RxSlotBuffer<'pool, S>` borrows `&'pool SlotPool` and `ExecutionContext<'engine>` borrows `&'engine NeuralRxEngine`, statically preventing use-after-free.

## Quickstart (CPU-Only / `mock-gpu` Mode)

```bash
# 1. Generate deterministic parity test vectors
python3 sionna_model/export_neural_rx.py --mode synthetic --profile compact --out-dir sionna_model/test_vectors

# 2. Run all unit tests + compile_fail safety doctests
cargo test --workspace

# 3. Run triple-buffered benchmark + numerical parity verification
cargo run --release -p borrow-phy-bench -- \
  --streams 3 --slots 5000 --numerology 2 \
  --parity-dir sionna_model/test_vectors
```

## GPU / TensorRT 10 Build (`cuda-trt` Mode)

On an NVIDIA GPU host (Linux + CUDA 12+ + TensorRT 10+) or via the included Google Colab+ notebook (`notebooks/BorrowPHY_Colab_GPU_Pipeline.ipynb`):

```bash
# 1. Train Sionna PUSCH ResNet-2D neural receiver & export ONNX + parity vectors
python3 sionna_model/export_neural_rx.py --mode sionna --profile compact --train-steps 200 --out-dir sionna_model/artifacts

# 2. Compile FP16 TensorRT engine
trtexec --onnx=sionna_model/artifacts/neural_rx.onnx \
        --saveEngine=sionna_model/artifacts/neural_rx_fp16.engine \
        --fp16 --memPoolSize=workspace:2048MiB

# 3. Build & run BorrowPHY against real CUDA + TensorRT 10
cargo run --release --no-default-features --features cuda-trt -p borrow-phy-bench -- \
  --streams 3 --slots 10000 --numerology 2 \
  --engine sionna_model/artifacts/neural_rx_fp16.engine \
  --parity-dir sionna_model/artifacts
```

## Repository Layout

- `crates/zeph-iq/` — Zero-copy pinned host ring buffers, CUDA streams/events, typestate slots.
- `crates/clasp-rx/` — RAII TensorRT 10 engine/context wrapper + C++17 shim (`cpp/trt_shim.cpp`).
- `crates/borrow-phy-core/` — `#![forbid(unsafe_code)]` multi-stream pipeline, parity verifier, C++ baseline spec.
- `crates/borrow-phy-bench/` — Latency/jitter/throughput benchmark harness + optional NVTX markers.
- `sionna_model/` — NVIDIA Sionna ResNet-2D neural receiver training & ONNX/test-vector export.
- `notebooks/` — Google Colab+ GPU execution & Google Drive sync notebook.
- `docs/EXECUTION_PLAN.md` — Complete 16-week research & publication roadmap.
