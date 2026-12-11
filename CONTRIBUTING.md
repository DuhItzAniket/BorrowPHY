# Contributing to BorrowPHY

BorrowPHY maintains strict systems and memory-safety invariants for academic reproducibility. Before opening a pull request, please verify all checks below:

## 1. Strict `unsafe` Isolation Policy
- `borrow-phy-core` enforces `#![forbid(unsafe_code)]`. Never weaken this lint.
- All CUDA runtime and TensorRT FFI `unsafe` code MUST live exclusively inside `crates/zeph-iq/src/ffi.rs` or `crates/clasp-rx/src/ffi.rs`.
- Every `unsafe` block and `unsafe impl` MUST be preceded by a `// SAFETY:` comment explaining the exact soundness invariant.
- Total `unsafe` LOC across the workspace must remain `< 300 LOC`. Verify with:
  ```bash
  python3 scripts/audit_unsafe.py
  ```

## 2. Verification Commands
```bash
# Clippy with all warnings denied
cargo clippy --workspace --all-targets -- -D warnings

# Unit tests + all 5 compile_fail safety doctests
cargo test --workspace

# Numerical parity + mock-gpu benchmark
python3 sionna_model/export_neural_rx.py --mode synthetic --profile compact --out-dir sionna_model/test_vectors
cargo run --release -p borrow-phy-bench -- --streams 3 --slots 2000 --numerology 2 --parity-dir sionna_model/test_vectors

# C++17 reference baseline & bug-injection suite
make -C crates/borrow-phy-core/cpp_baseline all
```
