//! Lock-free, cache-line-padded bounded MPMC ring buffer for zero-allocation slot index hand-off.
//!
//! Uses Dmitry Vyukov's bounded MPMC sequence-number algorithm in 100% safe Rust (`AtomicUsize`),
//! making `SlotPool` genuinely thread-safe (`Send + Sync`) under concurrent multi-threaded
//! `try_acquire` and `Drop` calls while contributing zero lines to the `unsafe` TCB audit.

use core::sync::atomic::{AtomicUsize, Ordering};

#[repr(align(64))]
struct CachePadded<T>(T);

#[repr(align(64))]
struct Cell {
    sequence: AtomicUsize,
    value: AtomicUsize,
}

/// Bounded, lock-free multi-producer / multi-consumer (MPMC) ring buffer of slot indices.
///
/// Capacity is rounded up to the next power of two for bitmask indexing.
/// Safe for concurrent calls to [`Self::try_push`] and [`Self::try_pop`] from any number of threads.
pub struct LockFreeIndexRing {
    mask: usize,
    capacity: usize,
    cells: Box<[Cell]>,
    enqueue_pos: CachePadded<AtomicUsize>,
    dequeue_pos: CachePadded<AtomicUsize>,
}

/// Backwards-compatible alias for [`LockFreeIndexRing`].
pub type SpscIndexRing = LockFreeIndexRing;

impl LockFreeIndexRing {
    /// Create a new lock-free MPMC ring buffer capable of holding at least `min_capacity` indices.
    #[must_use]
    pub fn with_capacity(min_capacity: usize) -> Self {
        let capacity = min_capacity.max(2).next_power_of_two();
        let mut cells = Vec::with_capacity(capacity);
        for i in 0..capacity {
            cells.push(Cell {
                sequence: AtomicUsize::new(i),
                value: AtomicUsize::new(0),
            });
        }
        Self {
            mask: capacity - 1,
            capacity,
            cells: cells.into_boxed_slice(),
            enqueue_pos: CachePadded(AtomicUsize::new(0)),
            dequeue_pos: CachePadded(AtomicUsize::new(0)),
        }
    }

    /// Maximum number of indices that can be queued simultaneously.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Approximate number of elements currently queued.
    #[must_use]
    pub fn len(&self) -> usize {
        let enq = self.enqueue_pos.0.load(Ordering::Acquire);
        let deq = self.dequeue_pos.0.load(Ordering::Acquire);
        enq.wrapping_sub(deq).min(self.capacity)
    }

    /// Returns `true` if no indices are currently queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Push a slot index into the ring. Returns `Err(index)` if the ring is full.
    ///
    /// Thread-safe for concurrent multi-producer invocation.
    pub fn try_push(&self, index: usize) -> Result<(), usize> {
        let mut pos = self.enqueue_pos.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.cells[pos & self.mask];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos) as isize;
            if diff == 0 {
                match self.enqueue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        cell.value.store(index, Ordering::Relaxed);
                        cell.sequence
                            .store(pos.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(updated) => pos = updated,
                }
            } else if diff < 0 {
                return Err(index);
            } else {
                pos = self.enqueue_pos.0.load(Ordering::Relaxed);
            }
        }
    }

    /// Pop the oldest slot index from the ring, or `None` if empty.
    ///
    /// Thread-safe for concurrent multi-consumer invocation.
    #[must_use]
    pub fn try_pop(&self) -> Option<usize> {
        let mut pos = self.dequeue_pos.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.cells[pos & self.mask];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos.wrapping_add(1)) as isize;
            if diff == 0 {
                match self.dequeue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let val = cell.value.load(Ordering::Relaxed);
                        cell.sequence
                            .store(pos.wrapping_add(self.mask + 1), Ordering::Release);
                        return Some(val);
                    }
                    Err(updated) => pos = updated,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.dequeue_pos.0.load(Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LockFreeIndexRing, SpscIndexRing};
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn fifo_order_and_backpressure() {
        let ring = SpscIndexRing::with_capacity(4);
        assert_eq!(ring.capacity(), 4);
        assert!(ring.is_empty());

        for i in 0..4 {
            assert_eq!(ring.try_push(i), Ok(()));
        }
        assert_eq!(ring.try_push(99), Err(99));
        assert_eq!(ring.len(), 4);

        for i in 0..4 {
            assert_eq!(ring.try_pop(), Some(i));
        }
        assert_eq!(ring.try_pop(), None);
        assert!(ring.is_empty());
    }

    #[test]
    fn concurrent_mpmc_stress_no_duplicates_or_loss() {
        let num_slots = 16usize;
        let ring = Arc::new(LockFreeIndexRing::with_capacity(num_slots));
        for i in 0..num_slots {
            ring.try_push(i).expect("seed slot");
        }

        let mut handles = Vec::new();
        for _ in 0..8 {
            let r = Arc::clone(&ring);
            handles.push(thread::spawn(move || {
                let mut acquired = 0usize;
                for _ in 0..5_000 {
                    if let Some(id) = r.try_pop() {
                        assert!(id < num_slots);
                        acquired += 1;
                        while r.try_push(id).is_err() {
                            thread::yield_now();
                        }
                    }
                }
                acquired
            }));
        }

        let total: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(total > 0);

        // Every single unique slot index 0..num_slots must be present exactly once.
        let mut seen = vec![false; num_slots];
        while let Some(id) = ring.try_pop() {
            assert!(!seen[id], "duplicate slot_id {id} detected in MPMC ring");
            seen[id] = true;
        }
        assert!(seen.iter().all(|&s| s), "lost slot_id in MPMC ring");
    }
}
