#!/usr/bin/env python3
"""
BorrowPHY — Publication Table & SVG Figure Generator.

Ingests `rust_vs_cpp_gpu_sweep.csv` (produced by BorrowPHY Colab+ GPU Pipeline)
and generates:
  1. Markdown & LaTeX comparison tables (`rust_vs_cpp_table.md`, `rust_vs_cpp_table.tex`)
  2. Crisp, publication-style SVG plots (`throughput_scaling.svg`, `latency_p50_p999.svg`)
     with zero external dependencies so they render natively on GitHub and in papers.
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
        "| Runtime | Streams | Throughput (slots/s) | Coded Mbps | P50 (µs) | P99 (µs) | P99.9 (µs) | Jitter (µs) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rt = "**BorrowPHY (Rust)**" if r["runtime"] == "rust" else "C++17 Baseline"
        lines.append(
            f"| {rt} | {r['streams']} | {float(r['slots_per_sec']):.1f} | "
            f"{float(r['mbps']):.2f} | {float(r['p50_us']):.2f} | {float(r['p99_us']):.2f} | "
            f"{float(r['p999_us']):.2f} | {float(r['jitter_us']):.2f} |"
        )
    return "\n".join(lines)


def emit_latex_table(rows: list[dict[str, str]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{BorrowPHY (Safe Rust + TensorRT) vs.\ C++17 Reference Baseline across concurrent CUDA streams (10,000 slots per point).}",
        r"\label{tab:rust-vs-cpp}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Runtime & Streams & Slots/s & Mbps & P50 ($\mu$s) & P99 ($\mu$s) & P99.9 ($\mu$s) & Jitter ($\mu$s) \\",
        r"\midrule",
    ]
    for r in rows:
        rt = "BorrowPHY (Rust)" if r["runtime"] == "rust" else "C++17 Baseline"
        lines.append(
            f"{rt} & {r['streams']} & {float(r['slots_per_sec']):.1f} & {float(r['mbps']):.2f} & "
            f"{float(r['p50_us']):.2f} & {float(r['p99_us']):.2f} & {float(r['p999_us']):.2f} & "
            f"{float(r['jitter_us']):.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def generate_throughput_svg(rows: list[dict[str, str]], out_path: Path) -> None:
    rust_pts = [(int(r["streams"]), float(r["slots_per_sec"])) for r in rows if r["runtime"] == "rust"]
    cpp_pts = [(int(r["streams"]), float(r["slots_per_sec"])) for r in rows if r["runtime"] == "cpp"]
    streams = [s for s, _ in rust_pts]

    w, h = 760, 360
    ml, mr, mt, mb = 78, 30, 52, 58
    pw, ph = w - ml - mr, h - mt - mb
    y_max = max(v for _, v in rust_pts + cpp_pts) * 1.12
    y_min = 0.0

    def x_pos(idx: int) -> float:
        return ml + (idx + 0.5) * (pw / len(streams))

    def y_pos(val: float) -> float:
        return mt + ph * (1.0 - (val - y_min) / (y_max - y_min))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,system-ui,-apple-system,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#0d1117"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" fill="#e6edf3" font-size="16" font-weight="600">BorrowPHY (Safe Rust) vs. C++17 Baseline — GPU Throughput Scaling (10k slots)</text>',
    ]

    # Grid lines
    for i in range(6):
        val = y_max * i / 5.0
        y = y_pos(val)
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{val:.0f}</text>')

    # Grouped bars
    bar_w = (pw / len(streams)) * 0.30
    for idx, s in enumerate(streams):
        cx = x_pos(idx)
        rv = rust_pts[idx][1]
        cv = cpp_pts[idx][1]
        ry = y_pos(rv)
        cy = y_pos(cv)
        rh = mt + ph - ry
        ch = mt + ph - cy

        svg.append(f'<rect x="{cx - bar_w - 2:.1f}" y="{ry:.1f}" width="{bar_w:.1f}" height="{rh:.1f}" rx="3" fill="#f97316"/>')
        svg.append(f'<text x="{cx - bar_w/2 - 2:.1f}" y="{ry - 6:.1f}" text-anchor="middle" fill="#fdba74" font-size="10">{rv:.0f}</text>')

        svg.append(f'<rect x="{cx + 2:.1f}" y="{cy:.1f}" width="{bar_w:.1f}" height="{ch:.1f}" rx="3" fill="#38bdf8"/>')
        svg.append(f'<text x="{cx + bar_w/2 + 2:.1f}" y="{cy - 6:.1f}" text-anchor="middle" fill="#7dd3fc" font-size="10">{cv:.0f}</text>')

        svg.append(f'<text x="{cx:.1f}" y="{h - mb + 20}" text-anchor="middle" fill="#c9d1d9" font-size="12">{s} stream{"s" if s > 1 else ""}</text>')

    # Axes & labels
    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 20 {mt + ph/2})">Throughput (OFDM slots / sec)</text>')

    # Legend
    svg.append(f'<rect x="{w-260}" y="42" width="12" height="12" rx="2" fill="#f97316"/>')
    svg.append(f'<text x="{w-242}" y="52" fill="#e6edf3" font-size="11">BorrowPHY (Safe Rust)</text>')
    svg.append(f'<rect x="{w-115}" y="42" width="12" height="12" rx="2" fill="#38bdf8"/>')
    svg.append(f'<text x="{w-97}" y="52" fill="#e6edf3" font-size="11">C++17 Baseline</text>')
    svg.append("</svg>")
    out_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def generate_latency_svg(rows: list[dict[str, str]], out_path: Path) -> None:
    rust_p50 = [(int(r["streams"]), float(r["p50_us"])) for r in rows if r["runtime"] == "rust"]
    cpp_p50 = [(int(r["streams"]), float(r["p50_us"])) for r in rows if r["runtime"] == "cpp"]
    rust_p999 = [(int(r["streams"]), float(r["p999_us"])) for r in rows if r["runtime"] == "rust"]
    cpp_p999 = [(int(r["streams"]), float(r["p999_us"])) for r in rows if r["runtime"] == "cpp"]
    streams = [s for s, _ in rust_p50]

    w, h = 760, 360
    ml, mr, mt, mb = 78, 30, 52, 58
    pw, ph = w - ml - mr, h - mt - mb
    y_max = max(v for _, v in rust_p999 + cpp_p999) * 1.12

    def x_pos(idx: int) -> float:
        return ml + (idx + 0.5) * (pw / len(streams))

    def y_pos(val: float) -> float:
        return mt + ph * (1.0 - val / y_max)

    def polyline(pts: list[tuple[int, float]], color: str, dash: str = "") -> str:
        coords = " ".join(f"{x_pos(i):.1f},{y_pos(v):.1f}" for i, (_, v) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        circles = "".join(
            f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(v):.1f}" r="4" fill="{color}"/>'
            for i, (_, v) in enumerate(pts)
        )
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{dash_attr} points="{coords}"/>{circles}'

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,system-ui,-apple-system,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#0d1117"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" fill="#e6edf3" font-size="16" font-weight="600">End-to-End Slot Latency (P50 &amp; P99.9) — BorrowPHY Rust vs. C++17</text>',
    ]

    for i in range(6):
        val = y_max * i / 5.0
        y = y_pos(val)
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{val:.0f}</text>')

    # 5G NR mu=1 500 us reference line
    y_500 = y_pos(500.0)
    svg.append(f'<line x1="{ml}" y1="{y_500:.1f}" x2="{w-mr}" y2="{y_500:.1f}" stroke="#22c55e" stroke-width="1.2" stroke-dasharray="5,4"/>')
    svg.append(f'<text x="{w-mr-6}" y="{y_500-5:.1f}" text-anchor="end" fill="#4ade80" font-size="10">5G NR mu=1 slot budget (500 us)</text>')

    svg.append(polyline(rust_p50, "#f97316"))
    svg.append(polyline(cpp_p50, "#38bdf8"))
    svg.append(polyline(rust_p999, "#fb923c", dash="6,4"))
    svg.append(polyline(cpp_p999, "#7dd3fc", dash="6,4"))

    for idx, s in enumerate(streams):
        svg.append(f'<text x="{x_pos(idx):.1f}" y="{h - mb + 20}" text-anchor="middle" fill="#c9d1d9" font-size="12">{s} stream{"s" if s > 1 else ""}</text>')

    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 20 {mt + ph/2})">Latency (microseconds)</text>')

    # Legend
    svg.append(f'<line x1="{ml+12}" y1="50" x2="{ml+34}" y2="50" stroke="#f97316" stroke-width="2.5"/>')
    svg.append(f'<text x="{ml+40}" y="54" fill="#e6edf3" font-size="11">Rust P50</text>')
    svg.append(f'<line x1="{ml+110}" y1="50" x2="{ml+132}" y2="50" stroke="#38bdf8" stroke-width="2.5"/>')
    svg.append(f'<text x="{ml+138}" y="54" fill="#e6edf3" font-size="11">C++17 P50</text>')
    svg.append(f'<line x1="{ml+220}" y1="50" x2="{ml+242}" y2="50" stroke="#fb923c" stroke-width="2.5" stroke-dasharray="6,4"/>')
    svg.append(f'<text x="{ml+248}" y="54" fill="#e6edf3" font-size="11">Rust P99.9</text>')
    svg.append(f'<line x1="{ml+330}" y1="50" x2="{ml+352}" y2="50" stroke="#7dd3fc" stroke-width="2.5" stroke-dasharray="6,4"/>')
    svg.append(f'<text x="{ml+358}" y="54" fill="#e6edf3" font-size="11">C++17 P99.9</text>')
    svg.append("</svg>")
    out_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BorrowPHY paper tables and SVG figures from benchmark CSV")
    parser.add_argument("csv_path", type=Path, help="Path to rust_vs_cpp_gpu_sweep.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results"))
    args = parser.parse_args()

    rows = load_rows(args.csv_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    md = emit_markdown_table(rows)
    tex = emit_latex_table(rows)

    (args.out_dir / "rust_vs_cpp_table.md").write_text(md + "\n", encoding="utf-8")
    (args.out_dir / "rust_vs_cpp_table.tex").write_text(tex + "\n", encoding="utf-8")
    generate_throughput_svg(rows, args.out_dir / "throughput_scaling.svg")
    generate_latency_svg(rows, args.out_dir / "latency_p50_p999.svg")
    print(md)
    print(f"\nWrote Markdown, LaTeX, and SVG figures to {args.out_dir}")


if __name__ == "__main__":
    main()
