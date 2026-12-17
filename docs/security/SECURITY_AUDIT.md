# BorrowPHY — Security & Zero-Vulnerability Audit Report

Generated automatically by `scripts/security_audit.py`.

| Security Gate | Status | Details |
|---|---|---|
| Zero Third-Party Rust Crates (0 External CVEs) | **PASS** | 0 violations |
| Core Crate `#![forbid(unsafe_code)]` | **PASS** | 0 violations |
| C++17 `extern "C"` `catch(...)` Exception Guards | **PASS** | 0 violations |
| C++17 Stack/FORTIFY Hardening Flags | **PASS** | 0 violations |
| Panic-Free Untrusted Input Parsers (eCPRI/LDPC/Plan) | **PASS** | 0 violations |
| Python Static Security (No eval/exec/pickle/shell=True) | **PASS** | 0 violations |

## Supply-Chain & Memory-Safety Posture
- **Third-Party Rust Crates (`crates.io`)**: **`0`** — zero transitive crate CVEs by construction (SBOM in [`sbom.spdx.json`](sbom.spdx.json)).
- **Core Orchestrator (`borrow-phy-core`)**: `#![forbid(unsafe_code)]` — 0 unsafe lines across pipeline, O-RAN eCPRI BFP9 parser, 5G NR LDPC/CRC-24A/HARQ-IR decoder, and RCU engine bank.
- **C++17 TensorRT FFI Shim (`trt_shim.cpp`)**: Every `extern "C"` entry point wrapped in `try { ... } catch (...)` and compiled with `-fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wformat-security`.
- **Untrusted Packet / Binary Parsers**: Zero `.unwrap()`, `.expect()`, or `panic!()` on malformed O-RAN Split 7.2x eCPRI or engine plan buffers.
- **Undefined Behavior Gate**: CI executes `cargo +nightly miri test` and thread-isolated `CountingAllocator` zero-allocation proofs.
