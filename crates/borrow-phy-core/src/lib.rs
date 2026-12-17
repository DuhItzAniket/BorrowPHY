//! # BorrowPHY Core (`borrow-phy-core`)
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`) top-level runtime orchestrator for **BorrowPHY**.
//! Pipelines concurrent CUDA streams over `zeph-iq` typestate buffers and `clasp-rx`
//! RAII TensorRT execution contexts.

#![forbid(unsafe_code)]

pub mod fronthaul;
pub mod hot_swap;
pub mod ldpc_harq;
pub mod parity;
pub mod pipeline;

pub use fronthaul::{
    decompress_ecpri_bfp9_into_f16, decompress_ecpri_bfp9_into_f32, encode_ecpri_bfp9_symbol,
    parse_oran_uplane_header, FronthaulError, OranUplaneHeader, BFP9_BYTES_PER_PRB,
    ORAN_UPLANE_HEADER_BYTES,
};
pub use hot_swap::EngineBank;
pub use ldpc_harq::{
    attach_crc24a, crc24a, verify_crc24a, DecodeResult, HarqSoftBufferPool, NrLdpcDecoder,
    MAX_HARQ_PROCESSES,
};
pub use parity::{evaluate_llr_parity, read_f32_bin, ParityReport};
pub use pipeline::{
    CompletedOutput, PipelineConfig, PipelineError, SubmitOutcome, TripleBufferedPipeline,
};

#[cfg(test)]
mod tests {
    use super::*;
    use clasp_rx::{build_mock_plan, EngineSchema, NeuralRxEngine, TensorDtype};
    use zeph_iq::{OfdmGridShape, SlotPool};

    #[test]
    fn triple_buffered_pipeline_processes_burst_in_fifo_order() {
        let shape = OfdmGridShape::nr_pusch_compact();
        let plan = build_mock_plan(shape, TensorDtype::F32);
        let engine = NeuralRxEngine::from_plan_bytes(
            &plan,
            EngineSchema::for_pusch(shape, TensorDtype::F32),
        )
        .expect("engine");
        let pool = SlotPool::new(shape, 4).expect("pool");
        let mut pipe =
            TripleBufferedPipeline::new(&pool, &engine, PipelineConfig { num_streams: 3 })
                .expect("pipeline");

        let mut completed_seqs = Vec::new();
        for seq in 0..12_u64 {
            let outcome = pipe
                .submit_slot(seq, |iq| {
                    iq.fill(0.25);
                })
                .expect("submit");
            if let SubmitOutcome::EnqueuedAndRetired(out) = outcome {
                assert_eq!(out.slot.as_llr_slice().len(), shape.llr_len());
                completed_seqs.push(out.slot.seq());
            }
        }
        pipe.flush(|out| {
            completed_seqs.push(out.slot.seq());
        })
        .expect("flush");

        let expected: Vec<u64> = (0..12).collect();
        assert_eq!(completed_seqs, expected);
        assert_eq!(pipe.frames_submitted(), 12);
        assert_eq!(pipe.frames_completed(), 12);
        assert_eq!(pipe.frames_dropped(), 0);
        assert_eq!(pool.available(), 4);
    }

    #[test]
    fn open_loop_mode_tracks_drops_when_pool_exhausted() {
        use std::time::Instant;

        let shape = OfdmGridShape::nr_pusch_compact();
        let plan = build_mock_plan(shape, TensorDtype::F32);
        let engine = NeuralRxEngine::from_plan_bytes(
            &plan,
            EngineSchema::for_pusch(shape, TensorDtype::F32),
        )
        .expect("engine");
        let pool = SlotPool::new(shape, 2).expect("pool");
        let mut pipe =
            TripleBufferedPipeline::new(&pool, &engine, PipelineConfig { num_streams: 2 })
                .expect("pipeline");

        // Externally hold all slots from the pool so open-loop admission must drop the incoming frame.
        let _held_a = pool.try_acquire().expect("hold a");
        let _held_b = pool.try_acquire().expect("hold b");
        let outcome = pipe
            .try_submit_open_loop(7, Instant::now(), |_| {}, |_| {})
            .expect("open-loop submit");
        assert!(matches!(outcome, SubmitOutcome::FrameDropped { seq: 7 }));
        assert_eq!(pipe.frames_dropped(), 1);
    }

    #[test]
    fn f16_triple_buffered_pipeline_end_to_end() {
        use zeph_iq::{SampleDtype, F16};

        let shape = OfdmGridShape::nr_pusch_compact();
        let plan = build_mock_plan(shape, TensorDtype::F16);
        let engine = NeuralRxEngine::from_plan_bytes(
            &plan,
            EngineSchema::for_pusch(shape, TensorDtype::F16),
        )
        .expect("f16 engine");
        let pool = SlotPool::new_with_dtype(shape, SampleDtype::F16, 4).expect("f16 pool");
        let mut pipe =
            TripleBufferedPipeline::new(&pool, &engine, PipelineConfig { num_streams: 3 })
                .expect("f16 pipeline");

        let val = F16::from_f32(0.5);
        let mut completed = 0usize;
        for seq in 0..6_u64 {
            if let SubmitOutcome::EnqueuedAndRetired(out) = pipe
                .submit_slot_f16(seq, |iq| iq.fill(val))
                .expect("f16 submit")
            {
                let llrs = out.slot.as_llr_f16_slice();
                assert_eq!(llrs.len(), shape.llr_len());
                assert!((llrs[0].to_f32() - 1.0).abs() < 1e-2);
                completed += 1;
            }
        }
        pipe.flush(|out| {
            let llrs = out.slot.as_llr_f16_slice();
            assert!((llrs[0].to_f32() - 1.0).abs() < 1e-2);
            completed += 1;
        })
        .expect("f16 flush");
        assert_eq!(completed, 6);
    }
}
