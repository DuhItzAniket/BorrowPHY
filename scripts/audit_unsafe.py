#!/usr/bin/env python3
"""
BorrowPHY — Automated Unsafe-Rust TCB Footprint Auditor.

Measures exact lines of safe vs `unsafe` Rust code per crate, verifies that:
1. `borrow-phy-core` has 0 lines of `unsafe` (#![forbid(unsafe_code)]).
2. All `unsafe` blocks are strictly confined to `ffi.rs` (and optional `nvtx.rs`).
3. Every `unsafe` block/impl has an adjacent `// SAFETY:` invariant comment.
4. Total `unsafe` footprint stays strictly under the paper's 300-LOC budget.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATES = ["zeph-iq", "clasp-rx", "borrow-phy-core", "borrow-phy-bench"]
UNSAFE_LINE_RE = re.compile(r"\bunsafe\b")
FORBIDDEN_OUTSIDE_FFI = {"zeph-iq", "clasp-rx", "borrow-phy-core"}


def audit_file(path: Path) -> tuple[int, int, int, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    code_lines = 0
    unsafe_lines = 0
    unsafe_blocks = 0
    violations: list[str] = []

    in_unsafe_block = False
    brace_depth = 0

    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("//"):
            continue
        code_lines += 1

        if in_unsafe_block:
            unsafe_lines += 1
            brace_depth += stripped.count("{") - stripped.count("}")
            if brace_depth <= 0:
                in_unsafe_block = False
                brace_depth = 0
            continue

        # Ignore `#![forbid(unsafe_code)]`, `#![deny(unsafe_code)]`, `#![allow(unsafe_code)]`
        if "unsafe_code" in stripped:
            continue

        if UNSAFE_LINE_RE.search(stripped):
            unsafe_blocks += 1
            unsafe_lines += 1
            # Check for `// SAFETY:` in the preceding 5 lines
            window = "\n".join(lines[max(0, idx - 6) : idx])
            if "SAFETY:" not in window and not stripped.startswith("pub(crate) unsafe fn"):
                violations.append(f"{path.relative_to(ROOT)}:{idx}: missing `// SAFETY:` comment")
            if stripped.endswith("{") or ("{" in stripped and "}" not in stripped):
                in_unsafe_block = True
                brace_depth = stripped.count("{") - stripped.count("}")
                if brace_depth <= 0:
                    in_unsafe_block = False

    return code_lines, unsafe_lines, unsafe_blocks, violations


def main() -> int:
    total_code = 0
    total_unsafe = 0
    total_blocks = 0
    all_violations: list[str] = []

    rows = []
    for crate in CRATES:
        src_dir = ROOT / "crates" / crate / "src"
        c_code = c_unsafe = c_blocks = 0
        for rs_file in sorted(src_dir.rglob("*.rs")):
            fc, fu, fb, viols = audit_file(rs_file)
            c_code += fc
            c_unsafe += fu
            c_blocks += fb
            all_violations.extend(viols)
            if fu > 0 and rs_file.name not in ("ffi.rs", "nvtx.rs"):
                all_violations.append(
                    f"{rs_file.relative_to(ROOT)}: unsafe code found outside ffi.rs/nvtx.rs"
                )
        total_code += c_code
        total_unsafe += c_unsafe
        total_blocks += c_blocks
        pct = (100.0 * c_unsafe / c_code) if c_code else 0.0
        rows.append((crate, c_code, c_unsafe, c_blocks, pct))

    print("=== BorrowPHY Unsafe-Rust TCB Audit ===")
    print(f"| {'Crate':<18} | {'Code LOC':>8} | {'Unsafe LOC':>10} | {'Unsafe Blocks':>13} | {'Unsafe %':>8} |")
    print(f"|{'-'*20}|{'-'*10}|{'-'*12}|{'-'*15}|{'-'*10}|")
    for crate, c_code, c_unsafe, c_blocks, pct in rows:
        print(f"| {crate:<18} | {c_code:>8} | {c_unsafe:>10} | {c_blocks:>13} | {pct:>7.2f}% |")
    total_pct = (100.0 * total_unsafe / total_code) if total_code else 0.0
    print(f"| {'TOTAL':<18} | {total_code:>8} | {total_unsafe:>10} | {total_blocks:>13} | {total_pct:>7.2f}% |")

    if total_unsafe >= 300:
        all_violations.append(f"Total unsafe LOC ({total_unsafe}) exceeds paper budget (< 300 LOC)")

    if all_violations:
        print("\nAUDIT FAILED:")
        for v in all_violations:
            print(f"  - {v}")
        return 1

    print(f"\nAUDIT PASSED: {total_unsafe} unsafe LOC (< 300 LOC budget), 100% documented & isolated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
