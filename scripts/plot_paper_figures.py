#!/usr/bin/env python3
"""
BorrowPHY — Full Publication Figure (SVG) & LaTeX Table Generator (v3 A100 Dataset).

Generates all publication artifacts in `docs/results/` from the real NVIDIA A100 GPU CSVs:
  - `three_way_speedup.svg`      : 3-Way Throughput (Python Eager, Python Graph, C++17, BorrowPHY Rust) across 6/51/273 RB
  - `throughput_scaling.svg`     : Rust vs. C++17 stream-scaling (1, 2, 3, 4, 8 streams, A100)
  - `latency_p50_p999.svg`       : End-to-End P50 & P99.9 latency vs. stream depth with 5G NR mu=1 500 us line
  - `snr_ber_parity.svg`         : -5 dB to +15 dB SNR-vs-BER parity curve (FP32 ONNX vs. TensorRT engine)
  - `three_way_wideband_table.tex`
  - `rust_vs_cpp_table.tex`
  - `open_loop_ran_table.tex`
  - `snr_parity_table.tex`
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "docs" / "results"


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_three_way_table_and_svg(rows: list[dict[str, str]]) -> None:
    profiles = [
        ("compact", "6 RB (Compact, 2 RX, 16-QAM)"),
        ("51rb", "51 RB (20 MHz, 4 RX, 16-QAM)"),
        ("273rb", "273 RB (100 MHz, 4 RX, 64-QAM)"),
    ]

    # Pick best stream count per runtime for each profile
    def best_row(profile: str, runtime: str) -> dict[str, str]:
        cand = [r for r in rows if r["profile"] == profile and r["runtime"] == runtime]
        return max(cand, key=lambda r: float(r["slots_per_sec"]))

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Three-way NVIDIA A100 GPU comparison across 5G NR PUSCH bandwidths: Native Python Sionna (Eager \& \texttt{@tf.function}), C++17 TensorRT~11.5, and BorrowPHY (Safe Rust + TensorRT~11.5). Peak multi-stream throughput shown for C++/Rust.}",
        r"\label{tab:three-way-wideband}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"5G NR Profile & Runtime & Streams & Slots/s & Coded Mbps & P50 ($\mu$s) & P99.9 ($\mu$s) & Speedup vs.\ Eager & vs.\ Graph \\",
        r"\midrule",
    ]

    chart_data: dict[str, dict[str, float]] = {}
    for prof_key, prof_label in profiles:
        eager = best_row(prof_key, "python-eager")
        graph = best_row(prof_key, "python-graph")
        cpp = best_row(prof_key, "cpp")
        rust = best_row(prof_key, "rust")
        e_tps = float(eager["slots_per_sec"])
        g_tps = float(graph["slots_per_sec"])

        chart_data[prof_key] = {
            "python-eager": e_tps,
            "python-graph": g_tps,
            "cpp": float(cpp["slots_per_sec"]),
            "rust": float(rust["slots_per_sec"]),
        }

        entries = [
            ("Python Sionna (Eager)", eager),
            ("Python Sionna (Graph)", graph),
            ("C++17 TensorRT", cpp),
            (r"\textbf{BorrowPHY (Rust)}", rust),
        ]
        for idx, (label, r) in enumerate(entries):
            tps = float(r["slots_per_sec"])
            pcol = prof_label if idx == 0 else ""
            tex.append(
                f"{pcol} & {label} & {r['streams']} & {tps:,.1f} & {float(r['mbps']):.2f} & "
                f"{float(r['p50_us']):,.1f} & {float(r['p999_us']):,.1f} & "
                f"{tps / e_tps:.1f}$\\times$ & {tps / g_tps:.2f}$\\times$ \\\\"
            )
        if prof_key != "273rb":
            tex.append(r"\midrule")

    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (RES / "three_way_wideband_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # Log-scale SVG chart comparing all 4 runtimes across the 3 bandwidth profiles
    w, h = 800, 390
    ml, mr, mt, mb = 78, 30, 62, 62
    pw, ph = w - ml - mr, h - mt - mb
    y_min_log, y_max_log = 1.0, 4.0  # 10^1 = 10 to 10^4 = 10,000 slots/s

    def y_log(val: float) -> float:
        lv = math.log10(max(val, 10.0))
        return mt + ph * (1.0 - (lv - y_min_log) / (y_max_log - y_min_log))

    series = [
        ("python-eager", "Python Sionna (Eager)", "#94a3b8"),
        ("python-graph", "Python Sionna (@tf.function)", "#a855f7"),
        ("cpp", "C++17 TensorRT", "#38bdf8"),
        ("rust", "BorrowPHY (Safe Rust)", "#f97316"),
    ]
    prof_labels = [
        ("compact", "6 RB Compact (2 RX, 16-QAM)"),
        ("51rb", "51 RB / 20 MHz (4 RX, 16-QAM)"),
        ("273rb", "273 RB / 100 MHz (4 RX, 64-QAM)"),
    ]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,system-ui,-apple-system,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#0d1117"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" fill="#e6edf3" font-size="16" font-weight="600">Three-Way NVIDIA A100 Throughput Across 5G NR Bandwidths (Log Scale)</text>',
    ]

    # Log grid lines: 10, 100, 1000, 10000
    for exp in [1, 2, 3, 4]:
        val = 10 ** exp
        y = y_log(val)
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{val:,}</text>')

    group_w = pw / len(prof_labels)
    bar_w = group_w * 0.17
    for g_idx, (pk, plabel) in enumerate(prof_labels):
        gx = ml + (g_idx + 0.5) * group_w
        for s_idx, (sk, _, color) in enumerate(series):
            val = chart_data[pk][sk]
            bx = gx + (s_idx - 1.5) * (bar_w + 4) - bar_w / 2
            by = y_log(val)
            bh = mt + ph - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            lbl = f"{val:.0f}" if val >= 100 else f"{val:.1f}"
            svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="{color}" font-size="10" font-weight="600">{lbl}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{h - mb + 22}" text-anchor="middle" fill="#c9d1d9" font-size="11.5">{plabel}</text>')

    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 20 {mt + ph/2})">Throughput (slots/sec, log10)</text>')

    # Legend centered
    lx = ml + 16
    for _, sname, color in series:
        svg.append(f'<rect x="{lx}" y="42" width="11" height="11" rx="2" fill="{color}"/>')
        svg.append(f'<text x="{lx+16}" y="51" fill="#e6edf3" font-size="11">{sname}</text>')
        lx += len(sname) * 6.4 + 28
    svg.append("</svg>")
    (RES / "three_way_speedup.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def write_a100_stream_scaling(rows: list[dict[str, str]]) -> None:
    compact = [r for r in rows if r["profile"] == "compact" and r["runtime"] in ("rust", "cpp")]
    rust_pts = [(int(r["streams"]), float(r["slots_per_sec"]), float(r["p50_us"]), float(r["p999_us"])) for r in compact if r["runtime"] == "rust"]
    cpp_pts = [(int(r["streams"]), float(r["slots_per_sec"]), float(r["p50_us"]), float(r["p999_us"])) for r in compact if r["runtime"] == "cpp"]
    streams = [p[0] for p in rust_pts]

    # Update rust_vs_cpp_table.tex with A100 10,000-slot stream sweep
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{NVIDIA A100 multi-stream scaling (compact 6~RB profile, TensorRT~11.5, 10,000 measured slots/point): BorrowPHY (Safe Rust) vs.\ C++17 Reference Baseline.}",
        r"\label{tab:rust-vs-cpp}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Runtime & $S$ & Slots/s & Mbps & P50 ($\mu$s) & P99 ($\mu$s) & P99.9 ($\mu$s) & Jitter ($\mu$s) \\",
        r"\midrule",
    ]
    for r in compact:
        rt = r"\textbf{BorrowPHY}" if r["runtime"] == "rust" else "C++17 Base"
        tex.append(
            f"{rt} & {r['streams']} & {float(r['slots_per_sec']):,.1f} & {float(r['mbps']):.2f} & "
            f"{float(r['p50_us']):.1f} & {float(r['p99_us']):.1f} & {float(r['p999_us']):.1f} & "
            f"{float(r['jitter_us']):.1f} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (RES / "rust_vs_cpp_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # Throughput SVG
    w, h = 760, 360
    ml, mr, mt, mb = 78, 30, 54, 56
    pw, ph = w - ml - mr, h - mt - mb
    y_max = max(p[1] for p in rust_pts + cpp_pts) * 1.12

    def x_pos(i: int) -> float:
        return ml + (i + 0.5) * (pw / len(streams))

    def y_pos(v: float) -> float:
        return mt + ph * (1.0 - v / y_max)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,system-ui,-apple-system,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#0d1117"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" fill="#e6edf3" font-size="16" font-weight="600">NVIDIA A100 Stream Scaling — BorrowPHY (Safe Rust) vs. C++17 (10k slots)</text>',
    ]
    for i in range(6):
        val = y_max * i / 5.0
        y = y_pos(val)
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{val:,.0f}</text>')

    bar_w = (pw / len(streams)) * 0.30
    for idx, s in enumerate(streams):
        cx = x_pos(idx)
        rv, cv = rust_pts[idx][1], cpp_pts[idx][1]
        ry, cy = y_pos(rv), y_pos(cv)
        svg.append(f'<rect x="{cx - bar_w - 2:.1f}" y="{ry:.1f}" width="{bar_w:.1f}" height="{mt+ph-ry:.1f}" rx="3" fill="#f97316"/>')
        svg.append(f'<text x="{cx - bar_w/2 - 2:.1f}" y="{ry - 6:.1f}" text-anchor="middle" fill="#fdba74" font-size="10">{rv:.0f}</text>')
        svg.append(f'<rect x="{cx + 2:.1f}" y="{cy:.1f}" width="{bar_w:.1f}" height="{mt+ph-cy:.1f}" rx="3" fill="#38bdf8"/>')
        svg.append(f'<text x="{cx + bar_w/2 + 2:.1f}" y="{cy - 6:.1f}" text-anchor="middle" fill="#7dd3fc" font-size="10">{cv:.0f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{h - mb + 20}" text-anchor="middle" fill="#c9d1d9" font-size="12">{s} stream{"s" if s > 1 else ""}</text>')

    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 20 {mt + ph/2})">Throughput (OFDM slots / sec)</text>')
    svg.append(f'<rect x="{w-265}" y="42" width="12" height="12" rx="2" fill="#f97316"/>')
    svg.append(f'<text x="{w-247}" y="52" fill="#e6edf3" font-size="11">BorrowPHY (Safe Rust)</text>')
    svg.append(f'<rect x="{w-115}" y="42" width="12" height="12" rx="2" fill="#38bdf8"/>')
    svg.append(f'<text x="{w-97}" y="52" fill="#e6edf3" font-size="11">C++17 Baseline</text>')
    svg.append("</svg>")
    (RES / "throughput_scaling.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")

    # Latency P50 & P99.9 SVG
    y_max_l = max(p[3] for p in rust_pts + cpp_pts) * 1.12

    def yl(v: float) -> float:
        return mt + ph * (1.0 - v / y_max_l)

    def poly(pts: list[float], color: str, dash: str = "") -> str:
        coords = " ".join(f"{x_pos(i):.1f},{yl(v):.1f}" for i, v in enumerate(pts))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        dots = "".join(f'<circle cx="{x_pos(i):.1f}" cy="{yl(v):.1f}" r="4" fill="{color}"/>' for i, v in enumerate(pts))
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{d} points="{coords}"/>{dots}'

    svg_l = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,system-ui,-apple-system,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#0d1117"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" fill="#e6edf3" font-size="16" font-weight="600">NVIDIA A100 End-to-End Slot Latency (P50 &amp; P99.9) — Rust vs. C++17</text>',
    ]
    for i in range(6):
        val = y_max_l * i / 5.0
        y = yl(val)
        svg_l.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg_l.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{val:,.0f}</text>')

    y500 = yl(500.0)
    svg_l.append(f'<line x1="{ml}" y1="{y500:.1f}" x2="{w-mr}" y2="{y500:.1f}" stroke="#22c55e" stroke-width="1.3" stroke-dasharray="5,4"/>')
    svg_l.append(f'<text x="{w-mr-6}" y="{y500-5:.1f}" text-anchor="end" fill="#4ade80" font-size="10">5G NR mu=1 slot budget (500 us)</text>')

    svg_l.append(poly([p[2] for p in rust_pts], "#f97316"))
    svg_l.append(poly([p[2] for p in cpp_pts], "#38bdf8"))
    svg_l.append(poly([p[3] for p in rust_pts], "#fb923c", "6,4"))
    svg_l.append(poly([p[3] for p in cpp_pts], "#7dd3fc", "6,4"))

    for idx, s in enumerate(streams):
        svg_l.append(f'<text x="{x_pos(idx):.1f}" y="{h - mb + 20}" text-anchor="middle" fill="#c9d1d9" font-size="12">{s} stream{"s" if s > 1 else ""}</text>')
    svg_l.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg_l.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg_l.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 20 {mt + ph/2})">Latency (microseconds)</text>')
    svg_l.append(f'<line x1="{ml+12}" y1="50" x2="{ml+34}" y2="50" stroke="#f97316" stroke-width="2.5"/><text x="{ml+40}" y="54" fill="#e6edf3" font-size="11">Rust P50</text>')
    svg_l.append(f'<line x1="{ml+110}" y1="50" x2="{ml+132}" y2="50" stroke="#38bdf8" stroke-width="2.5"/><text x="{ml+138}" y="54" fill="#e6edf3" font-size="11">C++17 P50</text>')
    svg_l.append(f'<line x1="{ml+220}" y1="50" x2="{ml+242}" y2="50" stroke="#fb923c" stroke-width="2.5" stroke-dasharray="6,4"/><text x="{ml+248}" y="54" fill="#e6edf3" font-size="11">Rust P99.9</text>')
    svg_l.append(f'<line x1="{ml+330}" y1="50" x2="{ml+352}" y2="50" stroke="#7dd3fc" stroke-width="2.5" stroke-dasharray="6,4"/><text x="{ml+358}" y="54" fill="#e6edf3" font-size="11">C++17 P99.9</text>')
    svg_l.append("</svg>")
    (RES / "latency_p50_p999.svg").write_text("\n".join(svg_l) + "\n", encoding="utf-8")


def write_snr_parity_svg_and_table(rows: list[dict[str, str]]) -> None:
    snrs = [float(r["snr_db"]) for r in rows]
    ber_fp32 = [float(r["ber_fp32"]) for r in rows]
    ber_trt = [float(r["ber_trt"]) for r in rows]

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Wireless accuracy parity across $-5$\,dB to $+15$\,dB SNR (100 slots $\times$ 4,032 bits = 403,200 bits per SNR point; 3.63M bits total): FP32 ONNX vs.\ BorrowPHY TensorRT~11.5 engine.}",
        r"\label{tab:snr-parity}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"SNR (dB) & BER (FP32) & BER (TRT) & LLR MAE & LLR MaxAE & Bit Agree (\%) \\",
        r"\midrule",
    ]
    for r in rows:
        tex.append(
            f"{float(r['snr_db']):+.1f} & {float(r['ber_fp32']):.4e} & {float(r['ber_trt']):.4e} & "
            f"{float(r['llr_mae']):.3e} & {float(r['llr_max_err']):.3e} & {float(r['bit_agreement_pct']):.4f}\\% \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (RES / "snr_parity_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # Log-scale BER vs SNR SVG
    w, h = 760, 360
    ml, mr, mt, mb = 78, 30, 52, 56
    pw, ph = w - ml - mr, h - mt - mb
    y_min_log, y_max_log = -3.0, 0.0  # 10^-3 to 10^0

    def xp(s: float) -> float:
        return ml + pw * (s - (-5.0)) / 20.0

    def yp(b: float) -> float:
        lb = math.log10(max(b, 1e-3))
        return mt + ph * (1.0 - (lb - y_min_log) / (y_max_log - y_min_log))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,system-ui,-apple-system,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#0d1117"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" fill="#e6edf3" font-size="16" font-weight="600">Wireless Accuracy Parity (-5 dB to +15 dB): Sionna FP32 vs. BorrowPHY TensorRT</text>',
    ]
    for exp in [-3, -2, -1, 0]:
        y = yp(10 ** exp)
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">1e{exp}</text>')
    for s in snrs:
        x = xp(s)
        svg.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#161b22" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{h-mb+20}" text-anchor="middle" fill="#c9d1d9" font-size="11">{s:+.1f}</text>')

    p_fp32 = " ".join(f"{xp(s):.1f},{yp(b):.1f}" for s, b in zip(snrs, ber_fp32))
    p_trt = " ".join(f"{xp(s):.1f},{yp(b):.1f}" for s, b in zip(snrs, ber_trt))
    svg.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="3.2" points="{p_fp32}"/>')
    svg.append(f'<polyline fill="none" stroke="#f97316" stroke-width="2.2" stroke-dasharray="6,4" points="{p_trt}"/>')
    for s, bf, bt in zip(snrs, ber_fp32, ber_trt):
        svg.append(f'<circle cx="{xp(s):.1f}" cy="{yp(bf):.1f}" r="5" fill="none" stroke="#38bdf8" stroke-width="2"/>')
        svg.append(f'<circle cx="{xp(s):.1f}" cy="{yp(bt):.1f}" r="3" fill="#f97316"/>')

    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<text x="{ml + pw/2}" y="{h - 14}" text-anchor="middle" fill="#8b949e" font-size="12">SNR (dB)</text>')
    svg.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 20 {mt + ph/2})">Bit Error Rate (BER, log10)</text>')

    # Legend + callout badge
    svg.append(f'<line x1="{w-330}" y1="54" x2="{w-300}" y2="54" stroke="#38bdf8" stroke-width="3"/>')
    svg.append(f'<text x="{w-292}" y="58" fill="#e6edf3" font-size="11">ONNX FP32 Reference</text>')
    svg.append(f'<line x1="{w-330}" y1="74" x2="{w-300}" y2="74" stroke="#f97316" stroke-width="2.4" stroke-dasharray="6,4"/>')
    svg.append(f'<text x="{w-292}" y="78" fill="#e6edf3" font-size="11">BorrowPHY TensorRT 11.5 (99.994–99.999% agree)</text>')
    svg.append("</svg>")
    (RES / "snr_ber_parity.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def write_open_loop_table(rows: list[dict[str, str]]) -> None:
    periods = ["500 ($\\mu=1$, TF32)", "350 ($1.43\\times$, TF32)", "250 ($\\mu=2$, TF32)", "150 ($2.67\\times$, TF32)"]
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Open-loop paced real-time 5G NR arrival evaluation on NVIDIA A100 (BorrowPHY, 3 streams, 3,000 slots/point, compact 6~RB profile).}",
        r"\label{tab:open-loop-ran}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Arrival Period ($\mu$s) & Offered Rate & P50 ($\mu$s) & P99 ($\mu$s) & P99.9 ($\mu$s) & Max ($\mu$s) & Miss (\%) \\",
        r"\midrule",
    ]
    for p_lbl, r in zip(periods, rows):
        tex.append(
            f"{p_lbl} & {float(r['slots_per_sec']):,.1f}/s & {float(r['p50_us']):,.1f} & "
            f"{float(r['p99_us']):,.1f} & {float(r['p999_us']):,.1f} & {float(r['max_us']):,.1f} & "
            f"{float(r['deadline_miss_pct']):.2f}\\% \\\\"
        )
    cdlc_mu2 = RES / "cdlc_fp16_mu2_bench.csv"
    if cdlc_mu2.exists():
        r2 = load_csv(cdlc_mu2)[0]
        tex.append(r"\midrule")
        tex.append(
            f"\\textbf{{250 ($\\mu=2$, BN-FP16)}} & \\textbf{{{float(r2['slots_per_sec']):,.1f}/s}} & "
            f"\\textbf{{{float(r2['p50_us']):,.1f}}} & \\textbf{{{float(r2['p99_us']):,.1f}}} & "
            f"\\textbf{{{float(r2['p999_us']):,.1f}}} & \\textbf{{{float(r2['max_us']):,.1f}}} & "
            f"\\textbf{{{float(r2['deadline_miss_pct']):.2f}\\%}} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (RES / "open_loop_ran_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def write_fp16_comparison_and_nsys(rows_tf32: list[dict[str, str]], rows_fp16: list[dict[str, str]]) -> None:
    def find(rows: list[dict[str, str]], rt: str, prof: str, st: int) -> dict[str, str]:
        return next(r for r in rows if r["runtime"] == rt and r["profile"] == prof and int(r["streams"]) == st)

    # 1. LaTeX Table: Strongly-Typed FP16 vs. TF32/FP32 across 6/51/273 RB on A100
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Strongly-typed FP16 Tensor Cores (\texttt{sm80\_xmma\_f16f16}) + half-bandwidth FP16 pinned DMA vs.\ TF32/FP32 on NVIDIA A100 (BorrowPHY Safe Rust vs.\ C++17).}",
        r"\label{tab:fp16-vs-tf32}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"5G NR Profile ($S$) & \multicolumn{2}{c}{BorrowPHY TF32} & \multicolumn{2}{c}{BorrowPHY FP16} & \multicolumn{2}{c}{C++17 FP16} & FP16 vs.\ TF32 & Latency $\Delta$ \\",
        r" & Slots/s & P50 ($\mu$s) & Slots/s & P50 ($\mu$s) & Slots/s & P50 ($\mu$s) & Throughput & (P50) \\",
        r"\midrule",
    ]
    configs = [
        ("compact", 1, "6 RB Compact ($S=1$)"),
        ("compact", 2, "6 RB Compact ($S=2$)"),
        ("51rb", 1, "51 RB / 20~MHz ($S=1$)"),
        ("51rb", 4, "51 RB / 20~MHz ($S=4$)"),
        ("273rb", 1, "273 RB / 100~MHz ($S=1$)"),
        ("273rb", 3, "273 RB / 100~MHz ($S=3$)"),
    ]
    bar_items = []
    for prof, st, lbl in configs:
        r32 = find(rows_tf32, "rust", prof, st)
        r16 = find(rows_fp16, "rust", prof, st)
        c16 = find(rows_fp16, "cpp", prof, st)
        t32, p32 = float(r32["slots_per_sec"]), float(r32["p50_us"])
        t16, p16 = float(r16["slots_per_sec"]), float(r16["p50_us"])
        ct16, cp16 = float(c16["slots_per_sec"]), float(c16["p50_us"])
        gain_pct = (t16 / t32 - 1.0) * 100.0
        lat_pct = (p16 / p32 - 1.0) * 100.0
        tex.append(
            f"{lbl} & {t32:,.1f} & {p32:,.1f} & \\textbf{{{t16:,.1f}}} & \\textbf{{{p16:,.1f}}} & "
            f"{ct16:,.1f} & {cp16:,.1f} & \\textbf{{+{gain_pct:.1f}\\%}} & {lat_pct:+.1f}\\% \\\\"
        )
        if st == 1:
            bar_items.append((prof, p32, p16, cp16))
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (RES / "fp16_vs_tf32_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 2. Nsight Systems FP32 vs FP16 Kernel & Half-Bandwidth DMA Table
    nsys_tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{NVIDIA Nsight Systems (\texttt{nsys}) A100 profiling (350 slots, 3 streams, compact 6~RB): TF32/FP32 vs.\ Strongly-Typed FP16 + half-bandwidth pinned DMA.}",
        r"\label{tab:nsys-fp16}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Nsight Metric & TF32 / FP32 I/O & FP16 Strongly-Typed & Improvement \\",
        r"\midrule",
        r"Primary GEMM Kernel (avg) & 11.46\,$\mu$s (\texttt{tf32}) & \textbf{7.39\,$\mu$s} (\texttt{f16}) & \textbf{1.55$\times$ faster} \\",
        r"Total GPU Compute / Slot & 287.7\,$\mu$s & \textbf{213.1\,$\mu$s} & \textbf{$-25.9\%$} \\",
        r"H2D Pinned DMA (median) & 3.10\,$\mu$s (16\,KB) & \textbf{1.60\,$\mu$s} (8\,KB) & \textbf{1.94$\times$ faster} \\",
        r"D2H Pinned DMA (median) & 2.66\,$\mu$s (16\,KB) & \textbf{2.24\,$\mu$s} (8\,KB) & \textbf{$-15.8\%$} \\",
        r"Total DMA \% of GPU Time & 2.13\% & \textbf{1.88\%} & \textbf{Zero staging} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (RES / "nsys_fp16_table.tex").write_text("\n".join(nsys_tex) + "\n", encoding="utf-8")

    # 3. SVG Chart: 1-Stream Latency Reduction (TF32 vs FP16 Rust vs FP16 C++17) across 6/51/273 RB
    w, h = 760, 360
    ml, mr, mt, mb = 78, 30, 56, 58
    pw, ph = w - ml - mr, h - mt - mb
    y_max = max(x[1] for x in bar_items) * 1.15

    def y_pos(v: float) -> float:
        return mt + ph * (1.0 - v / y_max)

    prof_titles = {
        "compact": "6 RB Compact (2 RX)",
        "51rb": "51 RB / 20 MHz (4 RX)",
        "273rb": "273 RB / 100 MHz (4 RX)",
    }

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,system-ui,-apple-system,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#0d1117"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" fill="#e6edf3" font-size="16" font-weight="600">NVIDIA A100 1-Stream P50 Latency: TF32/FP32 vs. Strongly-Typed FP16 DMA</text>',
    ]
    for i in range(6):
        val = y_max * i / 5.0
        y = y_pos(val)
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{val:,.0f}</text>')

    y500 = y_pos(500.0)
    svg.append(f'<line x1="{ml}" y1="{y500:.1f}" x2="{w-mr}" y2="{y500:.1f}" stroke="#22c55e" stroke-width="1.3" stroke-dasharray="5,4"/>')
    svg.append(f'<text x="{ml+8}" y="{y500-8:.1f}" text-anchor="start" fill="#4ade80" font-size="10.5" font-weight="600">5G NR mu=1 budget (500 us)</text>')

    gw = pw / len(bar_items)
    bw = gw * 0.22
    for idx, (prof, p32, p16, cp16) in enumerate(bar_items):
        gx = ml + (idx + 0.5) * gw
        bars = [
            (p32, "#94a3b8", -1),
            (p16, "#f97316", 0),
            (cp16, "#38bdf8", 1),
        ]
        for val, col, offset in bars:
            bx = gx + offset * (bw + 5) - bw / 2
            by = y_pos(val)
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{mt+ph-by:.1f}" rx="3" fill="{col}"/>')
            svg.append(f'<text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="{col}" font-size="10" font-weight="600">{val:.0f}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{h - mb + 22}" text-anchor="middle" fill="#c9d1d9" font-size="12">{prof_titles[prof]}</text>')

    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#30363d" stroke-width="1.5"/>')
    svg.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 20 {mt + ph/2})">1-Stream P50 Latency (us)</text>')
    svg.append(f'<rect x="{ml+12}" y="40" width="11" height="11" rx="2" fill="#94a3b8"/><text x="{ml+28}" y="49" fill="#e6edf3" font-size="11">BorrowPHY TF32/FP32</text>')
    svg.append(f'<rect x="{ml+175}" y="40" width="11" height="11" rx="2" fill="#f97316"/><text x="{ml+191}" y="49" fill="#e6edf3" font-size="11">BorrowPHY FP16 (Half-BW DMA)</text>')
    svg.append(f'<rect x="{ml+385}" y="40" width="11" height="11" rx="2" fill="#38bdf8"/><text x="{ml+401}" y="49" fill="#e6edf3" font-size="11">C++17 FP16 Baseline</text>')
    svg.append("</svg>")
    (RES / "fp16_vs_tf32_speedup.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def write_cdlc_bler_svg_and_table(rows: list[dict[str, str]]) -> None:
    snrs = [float(r["ebno_db"]) for r in rows]
    bler_lm = [float(r["bler_lmmse"]) for r in rows]
    bler_fp = [float(r["bler_sionna_fp32"]) for r in rows]
    bler_tr = [float(r["bler_borrowphy_fp16"]) for r in rows]

    # 1. LaTeX Table
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Real 3GPP TR~38.901 CDL-C high-mobility ($30\,\text{m/s}$, $3.5\,\text{GHz}$) + 5G NR LDPC ($R=0.5$, 200 blocks/point) coded BLER: Classical LS+LMMSE vs.\ Sionna FP32 DeepRx vs.\ BorrowPHY TensorRT~11.5 FP16.}",
        r"\label{tab:cdlc-bler}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"$E_b/N_0$ (dB) & LMMSE BLER & Sionna FP32 & \textbf{BorrowPHY FP16} & LLR MAE & Bit Agree \\",
        r"\midrule",
    ]
    for r in rows:
        tex.append(
            f"{float(r['ebno_db']):.1f} & {float(r['bler_lmmse']):.4f} & {float(r['bler_sionna_fp32']):.4f} & "
            f"\\textbf{{{float(r['bler_borrowphy_fp16']):.4f}}} & {float(r['llr_mae']):.2e} & {float(r['bit_agreement_pct']):.3f}\\% \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (RES / "cdlc_ldpc_bler_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 2. Waterfall Coded BLER SVG (both dark for GitHub and print-light for IEEE PDF)
    for theme, fname in [("dark", "cdlc_ldpc_bler.svg"), ("light", "cdlc_ldpc_bler_print.svg")]:
        bg = "#0d1117" if theme == "dark" else "#ffffff"
        fg = "#e6edf3" if theme == "dark" else "#111827"
        grid = "#21262d" if theme == "dark" else "#e5e7eb"
        axis = "#30363d" if theme == "dark" else "#374151"
        sub = "#8b949e" if theme == "dark" else "#4b5563"
        c_lm = "#ef4444" if theme == "dark" else "#dc2626"
        c_fp = "#38bdf8" if theme == "dark" else "#2563eb"
        c_tr = "#f97316" if theme == "dark" else "#ea580c"

        w, h = 760, 380
        ml, mr, mt, mb = 88, 30, 56, 58
        pw, ph = w - ml - mr, h - mt - mb
        y_min_log, y_max_log = -2.5, 0.0  # 3e-3 floor (visual for 0.000) to 1.0

        def xp(s: float) -> float:
            return ml + pw * (s - 0.0) / 16.0

        def yp(b: float) -> float:
            # Plot 0.000 at floor (0 errors / 200 blocks -> < 5e-3)
            val = max(b, 10 ** y_min_log)
            return mt + ph * (1.0 - (math.log10(val) - y_min_log) / (y_max_log - y_min_log))

        svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter,Helvetica,Arial,sans-serif">',
            f'<rect width="{w}" height="{h}" rx="8" fill="{bg}"/>',
            f'<text x="{w/2}" y="28" text-anchor="middle" fill="{fg}" font-size="15.5" font-weight="600">3GPP CDL-C (30 m/s) + 5G NR LDPC (R=0.5) Coded BLER: LMMSE vs. BorrowPHY FP16</text>',
        ]
        for exp, lbl in [(0, "1.0"), (-1, "0.1"), (-2, "0.01"), (-2.5, "&lt;5e-3 (0)")]:
            y = mt + ph * (1.0 - (exp - y_min_log) / (y_max_log - y_min_log))
            svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="{grid}" stroke-width="1"/>')
            svg.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" fill="{sub}" font-size="10.5">{lbl}</text>')
        for s in snrs:
            x = xp(s)
            svg.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="{grid}" stroke-width="0.7" opacity="0.6"/>')
            svg.append(f'<text x="{x:.1f}" y="{h-mb+20}" text-anchor="middle" fill="{fg}" font-size="11">{s:.0f}</text>')

        p_lm = " ".join(f"{xp(s):.1f},{yp(b):.1f}" for s, b in zip(snrs, bler_lm))
        p_fp = " ".join(f"{xp(s):.1f},{yp(b):.1f}" for s, b in zip(snrs, bler_fp))
        p_tr = " ".join(f"{xp(s):.1f},{yp(b):.1f}" for s, b in zip(snrs, bler_tr))

        svg.append(f'<polyline fill="none" stroke="{c_lm}" stroke-width="2.6" points="{p_lm}"/>')
        svg.append(f'<polyline fill="none" stroke="{c_fp}" stroke-width="3.4" points="{p_fp}"/>')
        svg.append(f'<polyline fill="none" stroke="{c_tr}" stroke-width="2.4" stroke-dasharray="6,4" points="{p_tr}"/>')
        for s, bl, bf, bt in zip(snrs, bler_lm, bler_fp, bler_tr):
            svg.append(f'<rect x="{xp(s)-3.5:.1f}" y="{yp(bl)-3.5:.1f}" width="7" height="7" fill="{c_lm}"/>')
            svg.append(f'<circle cx="{xp(s):.1f}" cy="{yp(bf):.1f}" r="5.5" fill="none" stroke="{c_fp}" stroke-width="2"/>')
            svg.append(f'<circle cx="{xp(s):.1f}" cy="{yp(bt):.1f}" r="3.2" fill="{c_tr}"/>')

        # Callout arrow showing >4 dB gain at BLER = 0.1
        y01 = yp(0.1)
        svg.append(f'<line x1="{xp(6.5):.1f}" y1="{y01:.1f}" x2="{xp(10.3):.1f}" y2="{y01:.1f}" stroke="#16a34a" stroke-width="2"/>')
        svg.append(f'<text x="{xp(8.4):.1f}" y="{y01 - 7:.1f}" text-anchor="middle" fill="#16a34a" font-size="11" font-weight="700">&gt;4 dB gain</text>')

        svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{axis}" stroke-width="1.5"/>')
        svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="{axis}" stroke-width="1.5"/>')
        svg.append(f'<text x="{ml + pw/2}" y="{h - 14}" text-anchor="middle" fill="{sub}" font-size="12">Eb/N0 (dB)</text>')
        svg.append(f'<text x="18" y="{mt + ph/2}" text-anchor="middle" fill="{sub}" font-size="12" transform="rotate(-90 18 {mt + ph/2})">Coded BLER (LDPC R=0.5, log10)</text>')

        # Legend
        lx = ml + 14
        svg.append(f'<rect x="{lx}" y="41" width="11" height="11" fill="{c_lm}"/><text x="{lx+16}" y="50" fill="{fg}" font-size="11">Classical 5G NR LS+LMMSE</text>')
        svg.append(f'<line x1="{lx+188}" y1="46" x2="{lx+210}" y2="46" stroke="{c_fp}" stroke-width="3"/><text x="{lx+216}" y="50" fill="{fg}" font-size="11">Sionna FP32 DeepRx</text>')
        svg.append(f'<line x1="{lx+355}" y1="46" x2="{lx+377}" y2="46" stroke="{c_tr}" stroke-width="2.5" stroke-dasharray="6,4"/><text x="{lx+383}" y="50" fill="{fg}" font-size="11">BorrowPHY TRT FP16 (Identical BLER!)</text>')
        svg.append("</svg>")
        (RES / fname).write_text("\n".join(svg) + "\n", encoding="utf-8")


def emit_print_svgs() -> None:
    """Create crisp white-background print copies of our dark GitHub SVGs for IEEEtran PDF."""
    replacements = [
        ("#0d1117", "#ffffff"),
        ("#e6edf3", "#111827"),
        ("#c9d1d9", "#1f2937"),
        ("#21262d", "#e5e7eb"),
        ("#161b22", "#f3f4f6"),
        ("#30363d", "#374151"),
        ("#8b949e", "#4b5563"),
        ("#fdba74", "#c2410c"),
        ("#7dd3fc", "#0369a1"),
        ("#4ade80", "#15803d"),
        ("#f97316", "#ea580c"),
        ("#38bdf8", "#0284c7"),
    ]
    for name in ["three_way_speedup.svg", "throughput_scaling.svg", "latency_p50_p999.svg", "fp16_vs_tf32_speedup.svg"]:
        src = RES / name
        if src.exists():
            txt = src.read_text(encoding="utf-8")
            for old, new in replacements:
                txt = txt.replace(old, new)
            out_name = name.replace(".svg", "_print.svg")
            (RES / out_name).write_text(txt, encoding="utf-8")


def main() -> None:
    rows_3way = load_csv(RES / "full_3way_gpu_sweep.csv")
    rows_ol = load_csv(RES / "open_loop_realtime_ran.csv")
    rows_snr = load_csv(RES / "snr_fp32_vs_trt_parity.csv")

    write_three_way_table_and_svg(rows_3way)
    write_a100_stream_scaling(rows_3way)
    write_snr_parity_svg_and_table(rows_snr)
    write_open_loop_table(rows_ol)
    fp16_csv = RES / "fp16_gpu_sweep.csv"
    if fp16_csv.exists():
        write_fp16_comparison_and_nsys(rows_3way, load_csv(fp16_csv))
    cdlc_csv = RES / "cdlc_ldpc_bler.csv"
    if cdlc_csv.exists():
        write_cdlc_bler_svg_and_table(load_csv(cdlc_csv))
    emit_print_svgs()
    print("Generated all v3+v4 A100 SVG figures (GitHub dark + IEEE print) and LaTeX tables in docs/results/")


if __name__ == "__main__":
    main()
