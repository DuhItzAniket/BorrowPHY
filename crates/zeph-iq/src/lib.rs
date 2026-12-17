//! # ZephIQ (`zeph-iq`)
//!
//! Zero-copy I/Q baseband ingestion, page-locked host ring buffers, and typestate-checked
//! asynchronous CUDA DMA transport for **BorrowPHY**.
//!
//! All `unsafe` CUDA runtime FFI calls are strictly isolated in the private [`ffi`] module.
//! The entire public API is 100% safe Rust.
//!
//! ## Compile-Time Safety Proofs
//!
//! ### 1. Preventing concurrent host mutation while DMA/GPU is in flight
//!
//! Once a [`PinnedSlot`] is submitted via [`PinnedSlot::submit_h2d`], ownership moves into
//! an [`InFlightSlot`], which exposes no host mutation methods:
//!
//! ```compile_fail
//! use zeph_iq::{CudaStream, OfdmGridShape, SlotPool};
//!
//! let pool = SlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let stream = CudaStream::new().unwrap();
//! let mut slot = pool.try_acquire().unwrap();
//! slot.as_iq_mut_slice()[0] = 1.0;
//!
//! let _in_flight = slot.submit_h2d(&stream).unwrap();
//! // COMPILE ERROR: value borrowed here after move (`slot` is now owned by the GPU stream).
//! slot.as_iq_mut_slice()[0] = 2.0;
//! ```
//!
//! ### 2. Preventing use-after-free by dropping the [`SlotPool`] while a slot is in flight
//!
//! Because [`InFlightSlot`] borrows `&'pool SlotPool`, the borrow checker rejects freeing
//! the underlying page-locked/device allocations while any slot is still live:
//!
//! ```compile_fail
//! use zeph_iq::{CudaStream, OfdmGridShape, SlotPool};
//!
//! let pool = SlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let stream = CudaStream::new().unwrap();
//! let slot = pool.try_acquire().unwrap();
//! let in_flight = slot.submit_h2d(&stream).unwrap();
//!
//! // COMPILE ERROR: cannot move out of `pool` because it is borrowed by `in_flight`.
//! drop(pool);
//! let _completed = in_flight.synchronize().unwrap();
//! ```
//!
//! ### 3. Preventing premature host reads of output LLRs before CUDA event synchronization
//!
//! An [`InFlightSlot`] does not implement `as_llr_slice()`; the caller must synchronize first:
//!
//! ```compile_fail
//! use zeph_iq::{CudaStream, OfdmGridShape, SlotPool};
//!
//! let pool = SlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let stream = CudaStream::new().unwrap();
//! let slot = pool.try_acquire().unwrap();
//! let in_flight = slot.submit_h2d(&stream).unwrap();
//!
//! // COMPILE ERROR: no method named `as_llr_slice` found for `RxSlotBuffer<'_, DeviceInFlight>`.
//! let _llrs = in_flight.as_llr_slice();
//! ```

//! ### 4. Preventing double-submission of the same [`PinnedSlot`] onto two concurrent streams
//!
//! Because `submit_h2d` consumes `PinnedSlot` by value (affine ownership), submitting the same
//! buffer to two CUDA streams simultaneously is rejected at compile time:
//!
//! ```compile_fail
//! use zeph_iq::{CudaStream, OfdmGridShape, SlotPool};
//!
//! let pool = SlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let s1 = CudaStream::new().unwrap();
//! let s2 = CudaStream::new().unwrap();
//! let slot = pool.try_acquire().unwrap();
//!
//! let _in_flight_1 = slot.submit_h2d(&s1).unwrap();
//! // COMPILE ERROR: use of moved value `slot`.
//! let _in_flight_2 = slot.submit_h2d(&s2).unwrap();
//! ```

#![deny(unsafe_code)]

mod ffi;
pub mod grid;
pub mod pool;
pub mod ring;
pub mod slot;
pub mod stream;

pub use ffi::{query_gpu_memory_info, CudaError, GpuMemoryInfo};
pub use grid::{Complex32, OfdmGridShape, SampleDtype, F16};
pub use pool::SlotPool;
pub use ring::{LockFreeIndexRing, SpscIndexRing};
pub use slot::{
    Completed, CompletedSlot, DeviceInFlight, DeviceSlotBindings, HostPinned, InFlightSlot,
    PinnedSlot, RxSlotBuffer, SlotState,
};
pub use stream::{CudaEvent, CudaGraphExec, CudaStream};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typestate_lifecycle_and_pool_recycling() {
        let shape = OfdmGridShape::nr_pusch_compact();
        let pool = SlotPool::new(shape, 3).expect("pool creation");
        let stream = CudaStream::new().expect("stream creation");

        assert_eq!(pool.capacity(), 3);
        assert_eq!(pool.available(), 3);

        let mut s0 = pool.try_acquire().expect("acquire slot 0");
        s0.set_seq(42);
        s0.as_iq_mut_slice()[0] = 0.75;
        assert_eq!(pool.available(), 2);

        let mut in_flight = s0.submit_h2d(&stream).expect("submit_h2d");
        let bindings = in_flight.device_bindings();
        assert_eq!(bindings.iq_len(), shape.iq_len());
        assert_eq!(bindings.llr_len(), shape.llr_len());
        assert_ne!(bindings.iq_device_addr(), 0);
        assert_ne!(bindings.llr_device_addr(), 0);

        in_flight.enqueue_d2h(&stream).expect("enqueue_d2h");
        assert!(in_flight.is_ready());

        let completed = in_flight.synchronize().expect("synchronize");
        assert_eq!(completed.seq(), 42);
        assert_eq!(completed.as_llr_slice().len(), shape.llr_len());

        // Recycle back to PinnedSlot, then drop to return to pool.
        let recycled = completed.recycle();
        assert_eq!(recycled.as_iq_slice()[0], 0.75);
        drop(recycled);
        assert_eq!(pool.available(), 3);
    }

    #[test]
    fn pool_exhaustion_returns_none_without_blocking() {
        let pool = SlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).expect("pool");
        let a = pool.try_acquire().expect("slot a");
        let b = pool.try_acquire().expect("slot b");
        assert!(pool.try_acquire().is_none());
        drop(a);
        assert!(pool.try_acquire().is_some());
        drop(b);
    }
}
