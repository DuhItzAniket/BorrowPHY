//! Lock-free, cache-line-padded SPSC ring buffer for zero-allocation slot index hand-off.
//!
//! Implemented in 100% safe Rust using `AtomicUsize` so the lock-free hot path
//! contributes zero lines to the `unsafe` audit footprint.

use core::sync::atomic::{AtomicUsize, Ordering};

#[repr(align(64))]
struct CachePadded<T>(T);

/// Bounded, wait-free single-producer / single-consumer (SPSC) ring buffer of slot indices.
///
/// Capacity is rounded up to the next power of two for bitmask indexing.
pub struct SpscIndexRing {
    mask: usize,
    capacity: usize,
    buffer: Box<[AtomicUsize]>,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
}

impl SpscIndexRing {
    /// Create a new SPSC ring buffer capable of holding at least `min_capacity` indices.
    #[must_use]
    pub fn with_capacity(min_capacity: usize) -> Self {
        let capacity = min_capacity.max(2).next_power_of_two();
        let mut buf = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            buf.push(AtomicUsize::new(0));
        }
        Self {
            mask: capacity - 1,
            capacity,
            buffer: buf.into_boxed_slice(),
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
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
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Returns `true` if no indices are currently queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Push a slot index into the ring. Returns `Err(index)` if the ring is full.
    pub fn try_push(&self, index: usize) -> Result<(), usize> {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.capacity {
            return Err(index);
        }
        self.buffer[head & self.mask].store(index, Ordering::Relaxed);
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pop the oldest slot index from the ring, or `None` if empty.
    #[must_use]
    pub fn try_pop(&self) -> Option<usize> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let val = self.buffer[tail & self.mask].load(Ordering::Relaxed);
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

#[cfg(test)]
mod tests {
    use super::SpscIndexRing;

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
}
