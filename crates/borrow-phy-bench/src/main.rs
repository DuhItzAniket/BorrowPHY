//! BorrowPHY end-to-end slot latency, throughput, tail-jitter, and numerical parity benchmark.

#![cfg_attr(not(feature = "nvtx"), forbid(unsafe_code))]

mod histogram;
mod nvtx;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use borrow_phy_core::{
    decompress_ecpri_bfp9_into_f16, decompress_ecpri_bfp9_into_f32, encode_ecpri_bfp9_symbol,
    evaluate_llr_parity, read_f32_bin, HarqSoftBufferPool, NrLdpcDecoder, PipelineConfig,
    SubmitOutcome, TripleBufferedPipeline, BFP9_BYTES_PER_PRB, ORAN_UPLANE_HEADER_BYTES,
};
use clasp_rx::{build_mock_plan, EngineSchema, NeuralRxEngine, TensorDtype};
use histogram::LatencyHistogram;
use nvtx::NvtxRange;
use zeph_iq::{query_gpu_memory_info, OfdmGridShape, SampleDtype, SlotPool, F16};

struct BenchArgs {
    num_streams: usize,
    warmup_slots: usize,
    measure_slots: usize,
    numerology: u8,
    profile: String,
    dtype: SampleDtype,
    engine_path: Option<PathBuf>,
    parity_dir: Option<PathBuf>,
    parity_tol: f32,
    csv_path: Option<PathBuf>,
    open_loop_period_us: Option<u64>,
    cuda_graph: bool,
    ecpri_bfp9: bool,
    ldpc_decode: bool,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            num_streams: 3,
            warmup_slots: 200,
            measure_slots: 2_000,
            numerology: 1,
            profile: "compact".to_string(),
            dtype: SampleDtype::F32,
            engine_path: None,
            parity_dir: None,
            parity_tol: 1e-2,
            csv_path: None,
            open_loop_period_us: None,
            cuda_graph: false,
            ecpri_bfp9: false,
            ldpc_decode: false,
        }
    }
}

fn parse_args() -> Result<BenchArgs, String> {
    let mut args = BenchArgs::default();
    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--streams" => {
                let v = it.next().ok_or("missing value for --streams")?;
                args.num_streams = v.parse().map_err(|_| format!("invalid --streams: {v}"))?;
            }
            "--warmup" => {
                let v = it.next().ok_or("missing value for --warmup")?;
                args.warmup_slots = v.parse().map_err(|_| format!("invalid --warmup: {v}"))?;
            }
            "--slots" => {
                let v = it.next().ok_or("missing value for --slots")?;
                args.measure_slots = v.parse().map_err(|_| format!("invalid --slots: {v}"))?;
            }
            "--numerology" => {
                let v = it.next().ok_or("missing value for --numerology")?;
                args.numerology = v.parse().map_err(|_| format!("invalid --numerology: {v}"))?;
            }
            "--profile" => {
                args.profile = it.next().ok_or("missing value for --profile")?;
            }
            "--dtype" => {
                let v = it.next().ok_or("missing value for --dtype")?;
                args.dtype = match v.as_str() {
                    "f32" | "fp32" => SampleDtype::F32,
                    "f16" | "fp16" => SampleDtype::F16,
                    other => return Err(format!("invalid --dtype '{other}' (expected f32 | f16)")),
                };
            }
            "--engine" => {
                let v = it.next().ok_or("missing value for --engine")?;
                args.engine_path = Some(PathBuf::from(v));
            }
            "--parity-dir" => {
                let v = it.next().ok_or("missing value for --parity-dir")?;
                args.parity_dir = Some(PathBuf::from(v));
            }
            "--parity-tol" => {
                let v = it.next().ok_or("missing value for --parity-tol")?;
                args.parity_tol = v.parse().map_err(|_| format!("invalid --parity-tol: {v}"))?;
            }
            "--csv" => {
                let v = it.next().ok_or("missing value for --csv")?;
                args.csv_path = Some(PathBuf::from(v));
            }
            "--open-loop-us" => {
                let v = it.next().ok_or("missing value for --open-loop-us")?;
                args.open_loop_period_us =
                    Some(v.parse().map_err(|_| format!("invalid --open-loop-us: {v}"))?);
            }
            "--cuda-graph" => {
                args.cuda_graph = true;
            }
            "--ecpri-bfp9" => {
                args.ecpri_bfp9 = true;
            }
            "--ldpc" => {
                args.ldpc_decode = true;
            }
            "--help" | "-h" => {
                println!(
                    "BorrowPHY Benchmark Harness\n\
                     Options:\n  \
                     --streams <N>         Concurrent CUDA streams (default: 3)\n  \
                     --warmup <N>          Warmup slots before timing (default: 200)\n  \
                     --slots <N>           Measured slots (default: 2000)\n  \
                     --numerology <1|2>    5G NR numerology (1=500us, 2=250us; default: 1)\n  \
                     --profile <name>      Grid profile: compact | 51rb | 273rb (default: compact)\n  \
                     --dtype <f32|f16>     I/O tensor & pinned DMA precision (default: f32)\n  \
                     --cuda-graph          Capture per-slot CUDA Graphs for single-call replay\n  \
                     --ecpri-bfp9          Ingest real O-RAN Split 7.2x BFP9 eCPRI U-Plane packets\n  \
                     --ldpc                Run in-runtime 16-process HARQ-IR + 5G NR LDPC + CRC-24A\n  \
                     --engine <path>       TensorRT .engine file (required for cuda-trt)\n  \
                     --parity-dir <dir>    Directory with iq_input.bin and llr_expected.bin\n  \
                     --parity-tol <f32>    MaxAE parity tolerance (default: 1e-2)\n  \
                     --open-loop-us <us>   Paced open-loop slot arrival interval (real-time RAN mode)\n  \
                     --csv <path>          Append summary metrics as CSV row"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let shape = match args.profile.as_str() {
        "compact" => OfdmGridShape::nr_pusch_compact(),
        "51rb" => OfdmGridShape::nr_pusch_51rb(),
        "273rb" => OfdmGridShape::nr_pusch_273rb(),
        other => {
            eprintln!("error: unsupported --profile '{other}' (expected compact | 51rb | 273rb)");
            return ExitCode::FAILURE;
        }
    };

    let slot_budget_us: u64 = match args.numerology {
        1 => 500,
        2 => 250,
        other => {
            eprintln!("error: unsupported --numerology {other} (expected 1 or 2)");
            return ExitCode::FAILURE;
        }
    };

    let trt_dtype = TensorDtype::from(args.dtype);
    let schema = EngineSchema::for_pusch(shape, trt_dtype);
    let engine = match &args.engine_path {
        Some(path) => match NeuralRxEngine::from_plan_file(path, schema) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("error loading TensorRT engine {}: {err}", path.display());
                return ExitCode::FAILURE;
            }
        },
        None => {
            let mock_plan = build_mock_plan(shape, trt_dtype);
            match NeuralRxEngine::from_plan_bytes(&mock_plan, schema) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error initializing mock engine: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
    };

    let pool_slots = args.num_streams + 1;
    let pool = match SlotPool::new_with_dtype(shape, args.dtype, pool_slots) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error creating SlotPool: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut pipeline = match TripleBufferedPipeline::new(
        &pool,
        &engine,
        PipelineConfig {
            num_streams: args.num_streams,
        },
    ) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error creating pipeline: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Optional numerical parity verification against Sionna FP32 ground-truth vectors.
    if let Some(dir) = &args.parity_dir {
        let iq_path = dir.join("iq_input.bin");
        let llr_path = dir.join("llr_expected.bin");
        let iq_vec = match read_f32_bin(&iq_path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error reading {}: {e}", iq_path.display());
                return ExitCode::FAILURE;
            }
        };
        let llr_expected = match read_f32_bin(&llr_path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error reading {}: {e}", llr_path.display());
                return ExitCode::FAILURE;
            }
        };
        if iq_vec.len() != shape.iq_len() || llr_expected.len() != shape.llr_len() {
            eprintln!(
                "parity vector length mismatch: iq={} (exp {}), llr={} (exp {})",
                iq_vec.len(),
                shape.iq_len(),
                llr_expected.len(),
                shape.llr_len()
            );
            return ExitCode::FAILURE;
        }

        let mut actual_llr = Vec::with_capacity(shape.llr_len());
        match args.dtype {
            SampleDtype::F32 => {
                let _ = pipeline
                    .submit_slot(0, |dst| dst.copy_from_slice(&iq_vec))
                    .expect("parity submit failed");
                pipeline
                    .flush(|out| actual_llr.extend_from_slice(out.slot.as_llr_slice()))
                    .expect("parity flush failed");
            }
            SampleDtype::F16 => {
                let iq_f16: Vec<F16> = iq_vec.iter().map(|&v| F16::from_f32(v)).collect();
                let _ = pipeline
                    .submit_slot_f16(0, |dst| dst.copy_from_slice(&iq_f16))
                    .expect("parity f16 submit failed");
                pipeline
                    .flush(|out| {
                        actual_llr.extend(out.slot.as_llr_f16_slice().iter().map(|v| v.to_f32()));
                    })
                    .expect("parity f16 flush failed");
            }
        }

        let report = evaluate_llr_parity(&actual_llr, &llr_expected);
        println!("=== Numerical Parity Verification ({:?}) ===", args.dtype);
        println!("  Elements compared  : {}", report.num_elements);
        println!("  MAE                : {:.6e}", report.mae);
        println!("  Max Absolute Error : {:.6e}", report.max_abs_err);
        println!("  RMSE               : {:.6e}", report.rmse);
        println!("  Sign mismatch rate : {:.4}%", report.sign_mismatch_rate * 100.0);
        if !report.within_tolerance(args.parity_tol) {
            eprintln!(
                "PARITY FAILED: max_abs_err ({:.6e}) exceeded {:.6e}",
                report.max_abs_err, args.parity_tol
            );
            return ExitCode::FAILURE;
        }
        println!("  Status             : PASS (max_abs_err <= {:.2e})\n", args.parity_tol);
    }

    // Pre-build reusable slot payload (zero conversion overhead on the hot path).
    let template_iq_f32: Vec<f32> = (0..shape.iq_len())
        .map(|i| (((i % 97) as f32) / 48.5) - 1.0)
        .collect();
    let template_iq_f16: Vec<F16> = template_iq_f32.iter().map(|&v| F16::from_f32(v)).collect();

    // Optional O-RAN Split 7.2x BFP9 eCPRI U-Plane symbol packet (pre-encoded for zero-alloc replay).
    let num_prbs = (shape.num_subcarriers / 12).min(256) as u16;
    let mut ecpri_pkt = vec![0_u8; ORAN_UPLANE_HEADER_BYTES + usize::from(num_prbs) * BFP9_BYTES_PER_PRB];
    if args.ecpri_bfp9 {
        if let Err(err) = encode_ecpri_bfp9_symbol(
            shape,
            &template_iq_f32,
            0,
            0,
            0,
            num_prbs,
            1,
            0,
            1,
            &mut ecpri_pkt,
        ) {
            eprintln!("error encoding O-RAN BFP9 eCPRI template packet: {err}");
            return ExitCode::FAILURE;
        }
    }

    // Optional in-runtime 5G NR HARQ-IR + QC-LDPC decoder workspace (pre-allocated once).
    let mut ldpc_dec = NrLdpcDecoder::new_rate_half(64);
    let mut harq_pool = HarqSoftBufferPool::new(ldpc_dec.n_bits());
    let mut llr_scratch = vec![0.0_f32; ldpc_dec.n_bits()];
    let mut tb_rx = [0_u8; 24];
    let mut ldpc_blocks_decoded = 0_u64;

    if args.cuda_graph {
        match pipeline.capture_cuda_graphs() {
            Ok(n) => println!("[BorrowPHY] Captured {n} per-slot CUDA Graphs for single-call replay"),
            Err(err) => {
                eprintln!("error capturing CUDA Graphs: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    // Warmup phase.
    {
        let _nvtx = NvtxRange::push(b"borrowphy_warmup\0");
        for seq in 0..args.warmup_slots as u64 {
            match args.dtype {
                SampleDtype::F32 => {
                    let _ = pipeline
                        .submit_slot(seq, |dst| dst.copy_from_slice(&template_iq_f32))
                        .expect("warmup submit");
                }
                SampleDtype::F16 => {
                    let _ = pipeline
                        .submit_slot_f16(seq, |dst| dst.copy_from_slice(&template_iq_f16))
                        .expect("warmup f16 submit");
                }
            }
        }
        pipeline.flush(|_| {}).expect("warmup flush");
    }

    // Measurement phase.
    let mut hist = LatencyHistogram::with_capacity(args.measure_slots);
    let dropped_before = pipeline.frames_dropped();
    let wall_start = Instant::now();
    {
        let _nvtx = NvtxRange::push(b"borrowphy_measure\0");
        let ecpri_mode = args.ecpri_bfp9;
        let ldpc_mode = args.ldpc_decode;
        let dtype_mode = args.dtype;
        let mut handle_retired = |out: borrow_phy_core::CompletedOutput<'_>| {
            if ldpc_mode {
                match dtype_mode {
                    SampleDtype::F32 => {
                        let src = out.slot.as_llr_slice();
                        let n = llr_scratch.len().min(src.len());
                        llr_scratch[..n].copy_from_slice(&src[..n]);
                    }
                    SampleDtype::F16 => {
                        let src = out.slot.as_llr_f16_slice();
                        for (d, &s) in llr_scratch.iter_mut().zip(src.iter()) {
                            *d = s.to_f32();
                        }
                    }
                }
                let pid = (out.slot.seq() as usize) % 16;
                if let Some((comb, tx_cnt)) = harq_pool.combine(pid, &llr_scratch, true) {
                    let _ = ldpc_dec.decode_to_tb(comb, 4, &mut tb_rx, tx_cnt);
                    ldpc_blocks_decoded += 1;
                }
            }
            hist.record_ns(out.latency.as_nanos() as u64);
        };

        if let Some(period_us) = args.open_loop_period_us {
            let period = Duration::from_micros(period_us);
            for i in 0..args.measure_slots as u64 {
                let target_arrival = wall_start + period.saturating_mul(i as u32);
                while Instant::now() < target_arrival {
                    let _ = pipeline.drain_ready(&mut handle_retired);
                    std::hint::spin_loop();
                }
                let seq = (args.warmup_slots as u64) + i;
                match args.dtype {
                    SampleDtype::F32 => {
                        let _ = pipeline
                            .try_submit_open_loop(
                                seq,
                                target_arrival,
                                |dst| {
                                    if ecpri_mode {
                                        let _ = decompress_ecpri_bfp9_into_f32(&ecpri_pkt, shape, 0, dst);
                                    } else {
                                        dst.copy_from_slice(&template_iq_f32);
                                    }
                                },
                                &mut handle_retired,
                            )
                            .expect("open-loop submit");
                    }
                    SampleDtype::F16 => {
                        let _ = pipeline
                            .try_submit_open_loop_f16(
                                seq,
                                target_arrival,
                                |dst| {
                                    if ecpri_mode {
                                        let _ = decompress_ecpri_bfp9_into_f16(&ecpri_pkt, shape, 0, dst);
                                    } else {
                                        dst.copy_from_slice(&template_iq_f16);
                                    }
                                },
                                &mut handle_retired,
                            )
                            .expect("open-loop f16 submit");
                    }
                }
            }
        } else {
            for i in 0..args.measure_slots as u64 {
                let seq = (args.warmup_slots as u64) + i;
                let outcome = match args.dtype {
                    SampleDtype::F32 => pipeline
                        .submit_slot(seq, |dst| {
                            if ecpri_mode {
                                let _ = decompress_ecpri_bfp9_into_f32(&ecpri_pkt, shape, 0, dst);
                            } else {
                                dst.copy_from_slice(&template_iq_f32);
                            }
                        })
                        .expect("measure submit"),
                    SampleDtype::F16 => pipeline
                        .submit_slot_f16(seq, |dst| {
                            if ecpri_mode {
                                let _ = decompress_ecpri_bfp9_into_f16(&ecpri_pkt, shape, 0, dst);
                            } else {
                                dst.copy_from_slice(&template_iq_f16);
                            }
                        })
                        .expect("measure f16 submit"),
                };
                if let SubmitOutcome::EnqueuedAndRetired(out) = outcome {
                    handle_retired(out);
                }
            }
        }
        pipeline.flush(&mut handle_retired).expect("measure flush");
    }
    let wall_elapsed = wall_start.elapsed();
    let dropped_during = pipeline.frames_dropped() - dropped_before;

    let summary = hist.summarize();
    let slots_per_sec = (summary.count as f64) / wall_elapsed.as_secs_f64();
    let throughput_mbps = (slots_per_sec * (shape.coded_bits_per_slot() as f64)) / 1e6;
    let over_budget = hist.count_over_budget(slot_budget_us * 1_000);
    let deadline_miss_pct = if summary.count > 0 {
        (over_budget as f64) * 100.0 / (summary.count as f64)
    } else {
        0.0
    };
    let drop_rate_pct = (dropped_during as f64) * 100.0 / (args.measure_slots.max(1) as f64);

    let dtype_tag = match args.dtype {
        SampleDtype::F32 => "f32",
        SampleDtype::F16 => "f16",
    };
    let graph_tag = if args.cuda_graph { "+cudagraph" } else { "" };
    let backend_label = if cfg!(feature = "cuda-trt") {
        "cuda-trt (NVIDIA TensorRT 10/11 + CUDA)"
    } else {
        "mock-gpu (CPU emulation)"
    };

    println!("=== BorrowPHY Benchmark Report ===");
    println!("  Backend            : {backend_label} [{dtype_tag}{graph_tag}]");
    if let Ok(mem) = query_gpu_memory_info() {
        println!(
            "  GPU VRAM           : {:.1} MiB free / {:.1} MiB total",
            (mem.free_bytes as f64) / (1024.0 * 1024.0),
            (mem.total_bytes as f64) / (1024.0 * 1024.0)
        );
    }
    println!("  Grid profile       : {} ({:?})", args.profile, shape.iq_dims());
    println!("  Concurrent streams : {}", args.num_streams);
    if args.ecpri_bfp9 || args.ldpc_decode {
        println!(
            "  L1 PHY stages      : ecpri_bfp9={} | harq_ldpc={} (decoded={})",
            args.ecpri_bfp9, args.ldpc_decode, ldpc_blocks_decoded
        );
    }
    println!("  Measured slots     : {}", summary.count);
    println!("  5G NR numerology   : mu={} ({} us slot budget)", args.numerology, slot_budget_us);
    println!("  Throughput         : {:.1} slots/sec | {:.2} Mbps (coded LLR)", slots_per_sec, throughput_mbps);
    println!(
        "  Latency (us)       : Min={:.2} | Mean={:.2} | P50={:.2} | P90={:.2} | P99={:.2} | P99.9={:.2} | Max={:.2}",
        summary.min_us, summary.mean_us, summary.p50_us, summary.p90_us, summary.p99_us, summary.p999_us, summary.max_us
    );
    println!("  Tail jitter (us)   : {:.2} (P99.9 - P50)", summary.tail_jitter_us);
    println!("  Deadline misses    : {} ({:.3}%)", over_budget, deadline_miss_pct);
    println!("  Frame drop rate    : {} ({:.3}%)", dropped_during, drop_rate_pct);

    if let Some(csv_path) = &args.csv_path {
        use std::fs::OpenOptions;
        use std::io::Write;
        let write_header = !csv_path.exists()
            || std::fs::metadata(csv_path).map(|m| m.len() == 0).unwrap_or(true);
        if let Some(parent) = csv_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match OpenOptions::new().create(true).append(true).open(csv_path) {
            Ok(mut f) => {
                if write_header {
                    let _ = writeln!(
                        f,
                        "runtime,backend,profile,streams,slots,numerology,slots_per_sec,mbps,min_us,mean_us,p50_us,p90_us,p99_us,p999_us,max_us,jitter_us,deadline_miss_pct,drop_rate_pct"
                    );
                }
                let base_short = if cfg!(feature = "cuda-trt") {
                    if args.dtype == SampleDtype::F16 { "cuda-trt-f16" } else { "cuda-trt" }
                } else if args.dtype == SampleDtype::F16 {
                    "mock-gpu-f16"
                } else {
                    "mock-gpu"
                };
                let backend_short = if args.cuda_graph {
                    format!("{base_short}-graph")
                } else {
                    base_short.to_string()
                };
                let _ = writeln!(
                    f,
                    "rust,{backend_short},{},{},{},{},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4}",
                    args.profile,
                    args.num_streams,
                    summary.count,
                    args.numerology,
                    slots_per_sec,
                    throughput_mbps,
                    summary.min_us,
                    summary.mean_us,
                    summary.p50_us,
                    summary.p90_us,
                    summary.p99_us,
                    summary.p999_us,
                    summary.max_us,
                    summary.tail_jitter_us,
                    deadline_miss_pct,
                    drop_rate_pct
                );
            }
            Err(e) => {
                eprintln!("warning: could not write CSV {}: {e}", csv_path.display());
            }
        }
    }

    ExitCode::SUCCESS
}
