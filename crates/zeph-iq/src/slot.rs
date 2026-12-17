//! Typestate-checked baseband slot buffers enforcing GPU/host lifetime safety at compile time.
//!
//! State machine:
//! ```text
//!   SlotPool::acquire()
//!          │
//!          ▼
//!   PinnedSlot<'pool>        (HostPinned: host may read/write I/Q pinned memory)
//!          │ .submit_h2d(&stream)
//!          ▼
//!   InFlightSlot<'pool>      (DeviceInFlight: host I/Q & LLR access forbidden at compile time;
//!          │                  device pointers bindable to TensorRT enqueueV3 + D2H copy)
//!          │ .synchronize()
//!          ▼
//!   CompletedSlot<'pool>     (Completed: host may read zero-copy LLR slice)
//!          │ .recycle()  or  drop() -> returned to SlotPool free ring
//!          ▼
//!   PinnedSlot<'pool>
//! ```

use core::marker::PhantomData;

use crate::ffi::{CudaError, ExclusiveSlotLease};
use crate::grid::{OfdmGridShape, SampleDtype, F16};
use crate::pool::SlotPool;
use crate::stream::CudaStream;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::HostPinned {}
    impl Sealed for super::DeviceInFlight {}
    impl Sealed for super::Completed {}
}

/// Marker trait for valid typestates of [`RxSlotBuffer`].
pub trait SlotState: sealed::Sealed {
    /// Whether dropping a slot in this state must synchronize its CUDA event first.
    const NEEDS_SYNC_ON_DROP: bool;
}

/// Host owns the page-locked I/Q buffer and may populate baseband samples.
#[derive(Debug)]
pub struct HostPinned;
impl SlotState for HostPinned {
    const NEEDS_SYNC_ON_DROP: bool = false;
}

/// Slot has been submitted to a CUDA stream (H2D DMA, TensorRT inference, and/or D2H DMA).
/// Host reads and writes to the underlying buffers are forbidden by the type system.
#[derive(Debug)]
pub struct DeviceInFlight;
impl SlotState for DeviceInFlight {
    const NEEDS_SYNC_ON_DROP: bool = true;
}

/// Associated CUDA event has completed; output LLRs are safely readable on the host.
#[derive(Debug)]
pub struct Completed;
impl SlotState for Completed {
    const NEEDS_SYNC_ON_DROP: bool = false;
}

/// Convenience alias for a host-owned page-locked I/Q slot buffer.
pub type PinnedSlot<'pool> = RxSlotBuffer<'pool, HostPinned>;

/// Convenience alias for an asynchronous GPU-owned in-flight slot buffer.
pub type InFlightSlot<'pool> = RxSlotBuffer<'pool, DeviceInFlight>;

/// Convenience alias for a synchronized slot buffer containing valid output LLRs.
pub type CompletedSlot<'pool> = RxSlotBuffer<'pool, Completed>;

/// Zero-copy device tensor address descriptor passed from `zeph-iq` to `clasp-rx`.
///
/// Lifetime `'slot` ties the bindings strictly to the mutable borrow of an [`InFlightSlot`],
/// guaranteeing the device buffers remain allocated and owned by the active stream.
#[derive(Debug)]
pub struct DeviceSlotBindings<'slot> {
    iq_addr: usize,
    iq_len: usize,
    llr_addr: usize,
    llr_len: usize,
    shape: OfdmGridShape,
    dtype: SampleDtype,
    _lifetime: PhantomData<&'slot mut ()>,
}

impl<'slot> DeviceSlotBindings<'slot> {
    /// Device address of the input I/Q tensor (`[B, 2*N_rx, N_sym, N_sc]`).
    #[must_use]
    pub const fn iq_device_addr(&self) -> usize {
        self.iq_addr
    }

    /// Number of scalar elements in the input I/Q tensor.
    #[must_use]
    pub const fn iq_len(&self) -> usize {
        self.iq_len
    }

    /// Device address of the output LLR tensor (`[B, N_sym, N_sc, bits_per_sym]`).
    #[must_use]
    pub const fn llr_device_addr(&self) -> usize {
        self.llr_addr
    }

    /// Number of scalar elements in the output LLR tensor.
    #[must_use]
    pub const fn llr_len(&self) -> usize {
        self.llr_len
    }

    /// OFDM resource grid geometry associated with this slot.
    #[must_use]
    pub const fn shape(&self) -> OfdmGridShape {
        self.shape
    }

    /// Element precision (`F32` or `F16`) of both device buffers.
    #[must_use]
    pub const fn dtype(&self) -> SampleDtype {
        self.dtype
    }
}

pub(crate) struct SlotInner<'pool> {
    pub(crate) pool: &'pool SlotPool,
    pub(crate) slot_id: usize,
    pub(crate) seq: u64,
    pub(crate) lease: ExclusiveSlotLease<'pool>,
}

/// Typestate-guarded baseband slot buffer borrowing from a [`SlotPool`].
///
/// The lifetime `'pool` ensures at compile time that the owning [`SlotPool`] cannot be
/// dropped while any slot buffer is still acquired or in flight on a CUDA stream.
#[must_use = "RxSlotBuffer holds a leased pinned/device slot; transition or explicitly drop it"]
pub struct RxSlotBuffer<'pool, S: SlotState> {
    inner: Option<SlotInner<'pool>>,
    _state: PhantomData<S>,
}

impl<'pool, S: SlotState> RxSlotBuffer<'pool, S> {
    pub(crate) fn from_inner(inner: SlotInner<'pool>) -> Self {
        Self {
            inner: Some(inner),
            _state: PhantomData,
        }
    }

    fn inner_ref(&self) -> &SlotInner<'pool> {
        self.inner
            .as_ref()
            .expect("RxSlotBuffer invariant: inner is always Some until consumed or dropped")
    }

    fn inner_mut(&mut self) -> &mut SlotInner<'pool> {
        self.inner
            .as_mut()
            .expect("RxSlotBuffer invariant: inner is always Some until consumed or dropped")
    }

    /// Pool-local slot index (`0..pool.capacity()`).
    #[must_use]
    pub fn slot_id(&self) -> usize {
        self.inner_ref().slot_id
    }

    /// Monotonic frame/slot sequence number assigned by the caller.
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.inner_ref().seq
    }

    /// OFDM resource grid geometry for this slot.
    #[must_use]
    pub fn shape(&self) -> OfdmGridShape {
        self.inner_ref().pool.shape()
    }

    /// Scalar element precision (`F32` or `F16`) for this slot.
    #[must_use]
    pub fn dtype(&self) -> SampleDtype {
        self.inner_ref().pool.dtype()
    }
}

impl<'pool> RxSlotBuffer<'pool, HostPinned> {
    /// Tag this slot with a monotonically increasing slot sequence number.
    pub fn set_seq(&mut self, seq: u64) {
        self.inner_mut().seq = seq;
    }

    /// Immutable view of the page-locked host FP32 I/Q buffer.
    #[must_use]
    pub fn as_iq_slice(&self) -> &[f32] {
        self.inner_ref().lease.host_iq_f32()
    }

    /// Mutable view of the page-locked host FP32 I/Q buffer for baseband ingestion.
    #[must_use]
    pub fn as_iq_mut_slice(&mut self) -> &mut [f32] {
        self.inner_mut().lease.host_iq_f32_mut()
    }

    /// Immutable view of the page-locked host FP16 I/Q buffer.
    #[must_use]
    pub fn as_iq_f16_slice(&self) -> &[F16] {
        self.inner_ref().lease.host_iq_f16()
    }

    /// Mutable view of the page-locked host FP16 I/Q buffer (half-bandwidth DMA).
    #[must_use]
    pub fn as_iq_f16_mut_slice(&mut self) -> &mut [F16] {
        self.inner_mut().lease.host_iq_f16_mut()
    }

    /// Enqueue an asynchronous Host-to-Device (H2D) DMA transfer on `stream` and transition
    /// ownership into [`InFlightSlot`].
    ///
    /// Consumes `self` by value so host code can no longer mutate the pinned I/Q buffer
    /// while the GPU DMA engine is reading from it.
    pub fn submit_h2d(mut self, stream: &CudaStream) -> Result<InFlightSlot<'pool>, CudaError> {
        let mut inner = self
            .inner
            .take()
            .expect("PinnedSlot inner must be present before submit_h2d");
        inner.lease.memcpy_h2d_async(stream.raw())?;
        inner.lease.record_event(stream.raw())?;
        Ok(RxSlotBuffer::from_inner(inner))
    }

    /// Enqueue H2D DMA during CUDA stream graph capture (without recording a host event
    /// inside the captured graph; completion event is recorded on `launch_graph`).
    pub fn submit_h2d_for_capture(
        mut self,
        stream: &CudaStream,
    ) -> Result<InFlightSlot<'pool>, CudaError> {
        let mut inner = self
            .inner
            .take()
            .expect("PinnedSlot inner must be present before submit_h2d_for_capture");
        inner.lease.memcpy_h2d_async(stream.raw())?;
        Ok(RxSlotBuffer::from_inner(inner))
    }

    /// Replay a pre-captured per-slot [`crate::CudaGraphExec`] (`[H2D -> TensorRT -> D2H]`)
    /// in a single `cudaGraphLaunch` call and transition ownership into [`InFlightSlot`].
    ///
    /// Verifies `graph.slot_id() == self.slot_id()` before launch so a graph captured for one
    /// slot's device addresses can never be replayed against a different slot.
    pub fn launch_graph(
        mut self,
        graph: &crate::stream::CudaGraphExec,
        stream: &CudaStream,
    ) -> Result<InFlightSlot<'pool>, CudaError> {
        let inner = self
            .inner
            .take()
            .expect("PinnedSlot inner must be present before launch_graph");
        if graph.slot_id() != inner.slot_id {
            // Re-insert so Drop cleanly returns the slot to the pool without leaking.
            self.inner = Some(inner);
            return Err(CudaError::new(-2, "CudaGraphExec slot_id mismatch"));
        }
        graph.launch(stream.raw())?;
        inner.lease.record_event(stream.raw())?;
        Ok(RxSlotBuffer::from_inner(inner))
    }
}

impl<'pool> RxSlotBuffer<'pool, DeviceInFlight> {
    /// Borrow zero-copy device tensor addresses for binding into TensorRT (`clasp-rx`).
    #[must_use]
    pub fn device_bindings(&mut self) -> DeviceSlotBindings<'_> {
        let inner = self.inner_mut();
        let shape = inner.pool.shape();
        let dtype = inner.pool.dtype();
        let iq_addr = inner.lease.device_iq_addr();
        let iq_len = inner.lease.device_iq_len();
        let llr_addr = inner.lease.device_llr_addr();
        let llr_len = inner.lease.device_llr_len();
        DeviceSlotBindings {
            iq_addr,
            iq_len,
            llr_addr,
            llr_len,
            shape,
            dtype,
            _lifetime: PhantomData,
        }
    }

    /// Enqueue an asynchronous Device-to-Host (D2H) copy of output LLRs on `stream`
    /// and record the completion event.
    pub fn enqueue_d2h(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        let inner = self.inner_mut();
        inner.lease.memcpy_d2h_async(stream.raw())?;
        inner.lease.record_event(stream.raw())?;
        Ok(())
    }

    /// Enqueue D2H DMA during CUDA stream graph capture (without recording a host event
    /// inside the captured graph).
    pub fn enqueue_d2h_for_capture(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        let inner = self.inner_mut();
        inner.lease.memcpy_d2h_async(stream.raw())?;
        Ok(())
    }

    /// Non-blocking query returning `true` if the recorded CUDA event has finished.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.inner_ref().lease.is_event_complete()
    }

    /// Synchronize on the slot's CUDA event and transition into [`CompletedSlot`],
    /// unlocking zero-copy host read access to the output LLR slice.
    pub fn synchronize(mut self) -> Result<CompletedSlot<'pool>, CudaError> {
        let inner = self
            .inner
            .take()
            .expect("InFlightSlot inner must be present before synchronize");
        inner.lease.sync_event()?;
        Ok(RxSlotBuffer::from_inner(inner))
    }
}

impl<'pool> RxSlotBuffer<'pool, Completed> {
    /// Zero-copy read-only view of the demapped FP32 Log-Likelihood Ratios (LLRs)
    /// in page-locked host memory.
    #[must_use]
    pub fn as_llr_slice(&self) -> &[f32] {
        self.inner_ref().lease.host_llr_f32()
    }

    /// Zero-copy read-only view of the demapped FP16 Log-Likelihood Ratios (LLRs)
    /// in page-locked host memory.
    #[must_use]
    pub fn as_llr_f16_slice(&self) -> &[F16] {
        self.inner_ref().lease.host_llr_f16()
    }

    /// Transition directly back into [`PinnedSlot`] for immediate reuse without
    /// round-tripping through the pool's free-list ring.
    pub fn recycle(mut self) -> PinnedSlot<'pool> {
        let inner = self
            .inner
            .take()
            .expect("CompletedSlot inner must be present before recycle");
        RxSlotBuffer::from_inner(inner)
    }
}

impl<S: SlotState> Drop for RxSlotBuffer<'_, S> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            if S::NEEDS_SYNC_ON_DROP {
                // Defensive synchronization on unexpected drop (e.g., panic unwind) so
                // GPU DMA never touches a slot that has been returned to the free pool.
                let _ = inner.lease.sync_event();
            }
            let pool = inner.pool;
            let slot_id = inner.slot_id;
            // Drop the exclusive lease BEFORE pushing slot_id back into the free ring.
            drop(inner.lease);
            pool.release_slot_id(slot_id);
        }
    }
}
