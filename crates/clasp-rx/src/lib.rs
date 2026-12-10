//! # ClaspRX (`clasp-rx`)
//!
//! RAII-safe NVIDIA TensorRT 10 execution engine wrapper for **BorrowPHY**.
//!
//! All `unsafe` TensorRT FFI calls are isolated in the private [`ffi`] module.
//! Public consumers (`borrow-phy-core`) interact only with 100% safe Rust types:
//! - [`NeuralRxEngine`] validates tensor names, shapes, directions, and dtypes at load time.
//! - [`ExecutionContext`] borrows `&'engine NeuralRxEngine` and binds [`zeph_iq::InFlightSlot`]
//!   device slices directly to `enqueueV3` with zero intermediate copies.
//!
//! ## Compile-Time Engine Lifetime Safety
//!
//! Dropping a [`NeuralRxEngine`] while an [`ExecutionContext`] still borrows it is a
//! compile-time error:
//!
//! ```compile_fail
//! use clasp_rx::{build_mock_plan, EngineSchema, NeuralRxEngine, TensorDtype};
//! use zeph_iq::OfdmGridShape;
//!
//! let shape = OfdmGridShape::nr_pusch_compact();
//! let plan = build_mock_plan(shape, TensorDtype::F32);
//! let engine = NeuralRxEngine::from_plan_bytes(
//!     &plan,
//!     EngineSchema::for_pusch(shape, TensorDtype::F32),
//! ).unwrap();
//! let _ctx = engine.create_context().unwrap();
//! // COMPILE ERROR: cannot move out of `engine` because it is borrowed by `_ctx`.
//! drop(engine);
//! let _ = &_ctx;
//! ```

#![deny(unsafe_code)]

pub mod engine;
mod ffi;
pub mod schema;

pub use engine::{build_mock_plan, ClaspError, ExecutionContext, NeuralRxEngine};
pub use ffi::TrtFfiError;
pub use schema::{EngineSchema, SchemaError, TensorDescriptor, TensorDtype};

#[cfg(test)]
mod tests {
    use super::*;
    use zeph_iq::{CudaStream, OfdmGridShape, SlotPool};

    #[test]
    fn load_time_validation_accepts_matching_schema() {
        let shape = OfdmGridShape::nr_pusch_compact();
        let plan = build_mock_plan(shape, TensorDtype::F32);
        let engine = NeuralRxEngine::from_plan_bytes(
            &plan,
            EngineSchema::for_pusch(shape, TensorDtype::F32),
        )
        .expect("matching schema should load cleanly");
        assert_eq!(engine.iq_descriptor().dims, vec![1, 4, 14, 72]);
        assert_eq!(engine.llr_descriptor().dims, vec![1, 14, 72, 4]);
    }

    #[test]
    fn load_time_validation_rejects_shape_mismatch() {
        let plan_shape = OfdmGridShape::nr_pusch_compact();
        let wrong_shape = OfdmGridShape::nr_pusch_51rb();
        let plan = build_mock_plan(plan_shape, TensorDtype::F32);
        let err = NeuralRxEngine::from_plan_bytes(
            &plan,
            EngineSchema::for_pusch(wrong_shape, TensorDtype::F32),
        )
        .err()
        .expect("mismatched shape must be rejected");
        assert!(matches!(err, ClaspError::Schema(SchemaError::ShapeMismatch { .. })));
    }

    #[test]
    fn load_time_validation_rejects_dtype_mismatch() {
        let shape = OfdmGridShape::nr_pusch_compact();
        let plan = build_mock_plan(shape, TensorDtype::F16);
        let err = NeuralRxEngine::from_plan_bytes(
            &plan,
            EngineSchema::for_pusch(shape, TensorDtype::F32),
        )
        .err()
        .expect("mismatched dtype must be rejected");
        assert!(matches!(err, ClaspError::Schema(SchemaError::DtypeMismatch { .. })));
    }

    #[test]
    fn zero_copy_enqueue_produces_expected_llrs() {
        let shape = OfdmGridShape::nr_pusch_compact();
        let plan = build_mock_plan(shape, TensorDtype::F32);
        let engine = NeuralRxEngine::from_plan_bytes(
            &plan,
            EngineSchema::for_pusch(shape, TensorDtype::F32),
        )
        .expect("engine");
        let mut ctx = engine.create_context().expect("context");
        let pool = SlotPool::new(shape, 2).expect("pool");
        let stream = CudaStream::new().expect("stream");

        let mut slot = pool.try_acquire().expect("slot");
        // Populate constant +0.5 real, -0.5 imag across all antennas/symbols/subcarriers.
        let plane = shape.num_ofdm_symbols * shape.num_subcarriers;
        let iq = slot.as_iq_mut_slice();
        for ant in 0..shape.num_rx_ant {
            for idx in 0..plane {
                iq[ant * plane + idx] = 0.5;
                iq[(shape.num_rx_ant + ant) * plane + idx] = -0.5;
            }
        }

        let mut in_flight = slot.submit_h2d(&stream).expect("h2d");
        ctx.enqueue_slot(&mut in_flight, &stream).expect("enqueue");
        in_flight.enqueue_d2h(&stream).expect("d2h");
        let completed = in_flight.synchronize().expect("sync");
        let llrs = completed.as_llr_slice();
        assert!((llrs[0] - 1.0).abs() < 1e-5);
        assert!((llrs[1] - (-1.0)).abs() < 1e-5);
    }
}
