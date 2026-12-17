//! Integration test proving strictly ZERO heap allocations on BorrowPHY's steady-state
//! real-time hot path across FP32, half-bandwidth FP16, CUDA-Graph replay, O-RAN eCPRI BFP9
//! decompression, HARQ-IR soft combining, 5G NR LDPC decoding, and CRC-24A verification.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use borrow_phy_core::{
    attach_crc24a, decompress_ecpri_bfp9_into_f16, encode_ecpri_bfp9_symbol, HarqSoftBufferPool,
    NrLdpcDecoder, PipelineConfig, SubmitOutcome, TripleBufferedPipeline, BFP9_BYTES_PER_PRB,
    ORAN_UPLANE_HEADER_BYTES,
};
use clasp_rx::{build_mock_plan, EngineSchema, NeuralRxEngine, TensorDtype};
use zeph_iq::{OfdmGridShape, SampleDtype, SlotPool};

struct CountingAllocator;

static COUNTING_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while atomically counting allocations
// when the hot-path measurement window is active.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded unchanged to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded unchanged to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn hot_path_performs_strictly_zero_heap_allocations() {
    let shape = OfdmGridShape::nr_pusch_compact(); // 6 RB = 72 SC, 14 sym, 2 RX
    let plan = build_mock_plan(shape, TensorDtype::F16);
    let engine = NeuralRxEngine::from_plan_bytes(
        &plan,
        EngineSchema::for_pusch(shape, TensorDtype::F16),
    )
    .expect("f16 engine");
    let pool = SlotPool::new_with_dtype(shape, SampleDtype::F16, 4).expect("f16 pool");
    let mut pipe = TripleBufferedPipeline::new(&pool, &engine, PipelineConfig { num_streams: 3 })
        .expect("pipeline");

    // Capture per-slot CUDA Graphs once during cold startup.
    let captured = pipe.capture_cuda_graphs().expect("capture graphs");
    assert_eq!(captured, 4);
    assert!(pipe.cuda_graphs_enabled());

    // Pre-build a real O-RAN Split 7.2x BFP9 eCPRI packet and LDPC/HARQ workspace before hot path.
    let src_iq = vec![0.35_f32; shape.iq_len()];
    let mut ecpri_pkt = [0_u8; ORAN_UPLANE_HEADER_BYTES + 6 * BFP9_BYTES_PER_PRB];
    encode_ecpri_bfp9_symbol(shape, &src_iq, 0, 0, 0, 6, 1, 0, 1, &mut ecpri_pkt).expect("encode");

    let mut ldpc = NrLdpcDecoder::new_rate_half(64);
    let mut harq = HarqSoftBufferPool::new(ldpc.n_bits());
    let mut tb_tx = [0_u8; 24];
    attach_crc24a(b"BorrowPHY-ZeroAlloc!!", &mut tb_tx).expect("crc");
    let mut llr_scratch = vec![0.0_f32; ldpc.n_bits()];
    let mut tb_rx = [0_u8; 24];

    // Warm up pipeline once before arming allocator counter.
    for seq in 0..4_u64 {
        let _ = pipe
            .try_submit_open_loop_f16(
                seq,
                Instant::now(),
                |iq| {
                    let _ = decompress_ecpri_bfp9_into_f16(&ecpri_pkt, shape, 0, iq);
                },
                |_| {},
            )
            .expect("warmup");
    }
    pipe.flush(|_| {}).expect("warmup flush");

    // === ARM ZERO-ALLOCATION GATE ===
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ACTIVE.store(true, Ordering::SeqCst);

    let mut retired = 0usize;
    for seq in 0..200_u64 {
        let outcome = pipe
            .try_submit_open_loop_f16(
                seq,
                Instant::now(),
                |iq| {
                    let _ = decompress_ecpri_bfp9_into_f16(&ecpri_pkt, shape, 0, iq);
                },
                |out| {
                    let llrs = out.slot.as_llr_f16_slice();
                    for (dst, &src) in llr_scratch.iter_mut().zip(llrs.iter()) {
                        *dst = src.to_f32();
                    }
                    if let Some((comb, tx_cnt)) = harq.combine((seq as usize) % 16, &llr_scratch, true)
                    {
                        let _ = ldpc.decode_to_tb(comb, 4, &mut tb_rx, tx_cnt);
                    }
                    retired += 1;
                },
            )
            .expect("hot-path open-loop submit");
        assert!(matches!(outcome, SubmitOutcome::Enqueued));
    }
    pipe.flush(|_| {
        retired += 1;
    })
    .expect("hot-path flush");

    COUNTING_ACTIVE.store(false, Ordering::SeqCst);
    let hot_allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    assert_eq!(retired, 200);
    assert_eq!(
        hot_allocs, 0,
        "HOT-PATH VIOLATION: expected 0 heap allocations during steady-state L1 execution, observed {hot_allocs}"
    );
}
