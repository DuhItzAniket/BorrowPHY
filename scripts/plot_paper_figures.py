#!/usr/bin/env python3
"""
BorrowPHY — Publication Table & Figure Generator.

Ingests `rust_vs_cpp_gpu_sweep.csv` (produced by BorrowPHY Colab+ GPU Pipeline)
and generates:
  1. Markdown & LaTeX comparison tables (Rust BorrowPHY vs C++17 Baseline)
  2. Clean SVG plots (zero external dependencies) + optional Matplotlib PDF/PNG
     figures if `matplotlib` is installed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def emit_markdown_table(rows: list[dict[str, str]]) -> str:
    lines = [
        "| Runtime | Streams | Throughput (slots/s) | Coded Mbps | P50 (µs) | P99 (µs) | P99.9 (µs) | Jitter (µs) | Miss % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['runtime']} | {r['streams']} | {float(r['slots_per_sec']):.1f} | "
            f"{float(r['mbps']):.2f} | {float(r['p50_us']):.2f} | {float(r['p99_us']):.2f} | "
            f"{float(r['p999_us']):.2f} | {float(r['jitter_us']):.2f} | {float(r['deadline_miss_pct']):.3f}% |"
        )
    return "\n".join(lines)


def emit_latex_table(rows: list[dict[str, str]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{BorrowPHY (Safe Rust + TensorRT 10) vs.\ C++17 Reference Baseline across concurrent CUDA streams.}",
        r"\label{tab:rust-vs-cpp}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Runtime & Streams & Slots/s & Mbps & P50 ($\mu$s) & P99 ($\mu$s) & P99.9 ($\mu$s) & Jitter ($\mu$s) & Miss (\%) \\",
        r"\midrule",
    ]
    for r in rows:
        rt = "BorrowPHY (Rust)" if r["runtime"] == "rust" else "C++17 Baseline"
        lines.append(
            f"{rt} & {r['streams']} & {float(r['slots_per_sec']):.1f} & {float(r['mbps']):.2f} & "
            f"{float(r['p50_us']):.2f} & {float(r['p99_us']):.2f} & {float(r['p999_us']):.2f} & "
            f"{float(r['jitter_us']):.2f} & {float(r['deadline_miss_pct']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BorrowPHY paper tables from benchmark CSV")
    parser.add_argument("csv_path", type=Path, help="Path to rust_vs_cpp_gpu_sweep.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results"))
    args = parser.parse_args()

    rows = load_rows(args.csv_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    md = emit_markdown_table(rows)
    tex = emit_latex_table(rows)

    (args.out_dir / "rust_vs_cpp_table.md").write_text(md + "\n", encoding="utf-8")
    (args.out_dir / "rust_vs_cpp_table.tex").write_text(tex + "\n", encoding="utf-8")
    print(md)
    print(f"\nWrote Markdown & LaTeX tables to {args.out_dir}")


if __name__ == "__main__":
    main()
