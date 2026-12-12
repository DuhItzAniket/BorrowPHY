//! Fixed-capacity, page-locked slot buffer pool backed by a lock-free SPSC free ring.

use crate::ffi::{CudaError, SlotStorage};
use crate::grid::{OfdmGridShape, SampleDtype};
use crate::ring::SpscIndexRing;
use crate::slot::{PinnedSlot, RxSlotBuffer, SlotInner};

/// Pre-allocated pool of paired page-locked host and GPU device slot buffers.
///
/// All `cudaHostAlloc` and `cudaMalloc` allocations happen once during construction.
/// Steady-state [`SlotPool::try_acquire`] and slot drop execute with zero heap allocations
/// and zero mutex locks.
pub struct SlotPool {
    shape: OfdmGridShape,
    dtype: SampleDtype,
    slots: Box<[SlotStorage]>,
    free_ring: SpscIndexRing,
}

impl SlotPool {
    /// Allocate a fixed pool of `num_slots` paired FP32 pinned-host and device buffers.
    ///
    /// For triple-buffered streaming (ingest N+1, infer N, D2H N-1), pass `num_slots >= 3`.
    pub fn new(shape: OfdmGridShape, num_slots: usize) -> Result<Self, CudaError> {
        Self::new_with_dtype(shape, SampleDtype::F32, num_slots)
    }

    /// Allocate a fixed pool of `num_slots` paired pinned-host and device buffers with
    /// explicit element precision (`SampleDtype::F32` or half-bandwidth `SampleDtype::F16`).
    pub fn new_with_dtype(
        shape: OfdmGridShape,
        dtype: SampleDtype,
        num_slots: usize,
    ) -> Result<Self, CudaError> {
        let count = num_slots.max(1);
        let iq_len = shape.iq_len();
        let llr_len = shape.llr_len();

        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(SlotStorage::new(iq_len, llr_len, dtype)?);
        }

        let free_ring = SpscIndexRing::with_capacity(count);
        for slot_id in 0..count {
            free_ring
                .try_push(slot_id)
                .expect("free_ring capacity is >= count");
        }

        Ok(Self {
            shape,
            dtype,
            slots: slots.into_boxed_slice(),
            free_ring,
        })
    }

    /// Number of pre-allocated slots in this pool.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Approximate number of slots currently free for acquisition.
    #[must_use]
    pub fn available(&self) -> usize {
        self.free_ring.len()
    }

    /// OFDM resource grid geometry configured for every slot in this pool.
    #[must_use]
    pub const fn shape(&self) -> OfdmGridShape {
        self.shape
    }

    /// Scalar element precision (`F32` or `F16`) configured for every slot in this pool.
    #[must_use]
    pub const fn dtype(&self) -> SampleDtype {
        self.dtype
    }

    /// Attempt to acquire a host-owned [`PinnedSlot`] without blocking or allocating.
    ///
    /// Returns `None` if all slots are currently in use (allowing the caller to measure
    /// real-time frame drops under overload).
    #[must_use]
    pub fn try_acquire(&self) -> Option<PinnedSlot<'_>> {
        let slot_id = self.free_ring.try_pop()?;
        let lease = self.slots[slot_id]
            .try_acquire()
            .expect("slot popped from free_ring must not be leased");
        Some(RxSlotBuffer::from_inner(SlotInner {
            pool: self,
            slot_id,
            seq: 0,
            lease,
        }))
    }

    pub(crate) fn release_slot_id(&self, slot_id: usize) {
        let res = self.free_ring.try_push(slot_id);
        debug_assert!(res.is_ok(), "released slot_id must fit in free_ring");
    }
}
