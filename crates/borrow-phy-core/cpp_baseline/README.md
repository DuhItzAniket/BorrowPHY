# C++ TensorRT Reference Baseline Specification (Phase 4)

To ensure apples-to-apples evaluation against **BorrowPHY** for USENIX ATC / IEEE ICMLCN / IEEE WCL, the C++ reference baseline (`cpp_baseline/baseline_rx.cpp`, implemented in Phase 4) MUST match every runtime parameter of `borrow-phy-core`:

## Parity Checklist
1. **Engine & Precision**: Identical serialized TensorRT 10 `.engine` file built with the exact same `trtexec --fp16` command.
2. **Memory Allocation**: Pre-allocated page-locked host buffers via `cudaHostAlloc(..., cudaHostAllocDefault)` and device buffers via `cudaMalloc` (zero per-slot allocations).
3. **Stream Topology**: Configurable `N in {1, 2, 3, 4, 8}` non-blocking streams (`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`), one `IExecutionContext` per stream, and `cudaEventDisableTiming` completion events.
4. **Execution Sequence per Slot**:
   - Host I/Q fill into pinned buffer `i`
   - `cudaMemcpyAsync(H2D)` on stream `s`
   - `IExecutionContext::setTensorAddress("iq_grid", ...)` + `setTensorAddress("llrs", ...)` + `enqueueV3(s)`
   - `cudaMemcpyAsync(D2H)` on stream `s`
   - `cudaEventRecord(ev[i], s)` -> `cudaEventSynchronize(ev[oldest])`
5. **Instrumentation**: Identical steady-state warmup (`500` slots), identical measurement window (`10,000+` slots), `std::chrono::steady_clock` per-slot latency recorded into identical HDR buckets (P50 / P99 / P99.9 / Max), and optional NVTX ranges for Nsight Systems (`nsys`) side-by-side timeline comparison.
6. **Memory-Safety Comparison Experiment**:
   - Intentional bug injection suite (3 bugs):
     1. Concurrent write to pinned I/Q buffer while `cudaMemcpyAsync(H2D)` is in flight.
     2. Premature `cudaFreeHost` / pool destruction while `enqueueV3` is pending.
     3. Reading host LLR buffer prior to `cudaEventSynchronize`.
   - Measure: **BorrowPHY** rejects all 3 at compile time (`0` runtime overhead); **C++** compiles cleanly and requires ASan/TSan/Compute-Sanitizer (which incur significant runtime overhead and miss asynchronous GPU DMA races without GPU-side instrumentation).
