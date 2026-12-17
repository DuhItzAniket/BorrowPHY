//! Zero-drop atomic generation switcher (`EngineBank`) for live neural-receiver profile hot-swap.
//!
//! Pre-loads multiple TensorRT `NeuralRxEngine` profiles (e.g., LoS, High-Doppler CDL-C,
//! or QPSK / 16-QAM / 64-QAM) and switches the active profile atomically via `AtomicUsize`
//! without pausing active CUDA streams or allocating on the real-time hot path.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use clasp_rx::{ClaspError, ExecutionContext, NeuralRxEngine};

/// Pre-loaded multi-profile neural receiver engine bank supporting lock-free atomic switching.
pub struct EngineBank {
    engines: Box<[NeuralRxEngine]>,
    active_idx: AtomicUsize,
    generation: AtomicU64,
}

impl EngineBank {
    /// Create a multi-profile engine bank from a non-empty list of validated [`NeuralRxEngine`]s.
    pub fn new(engines: Vec<NeuralRxEngine>) -> Result<Self, &'static str> {
        if engines.is_empty() {
            return Err("EngineBank requires at least one NeuralRxEngine");
        }
        Ok(Self {
            engines: engines.into_boxed_slice(),
            active_idx: AtomicUsize::new(0),
            generation: AtomicU64::new(1),
        })
    }

    /// Number of pre-loaded engine profiles in this bank.
    #[must_use]
    pub fn len(&self) -> usize {
        self.engines.len()
    }

    /// Always `false` because an `EngineBank` is guaranteed non-empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.engines.is_empty()
    }

    /// Current active profile index.
    #[must_use]
    pub fn active_index(&self) -> usize {
        self.active_idx.load(Ordering::Acquire)
    }

    /// Monotonically increasing generation counter incremented on every live profile swap.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Atomically switch the active profile index (`0..self.len()`) with zero locks and zero drops.
    ///
    /// Returns the new generation number on success, or `Err` if `index` is out of range.
    pub fn swap_active(&self, index: usize) -> Result<u64, &'static str> {
        if index >= self.engines.len() {
            return Err("target profile index out of range");
        }
        self.active_idx.store(index, Ordering::Release);
        Ok(self.generation.fetch_add(1, Ordering::AcqRel) + 1)
    }

    /// Borrow the currently active [`NeuralRxEngine`].
    #[must_use]
    pub fn active_engine(&self) -> &NeuralRxEngine {
        let idx = self.active_index();
        &self.engines[idx]
    }

    /// Pre-create one [`ExecutionContext`] per profile in this bank for zero-alloc per-TTI routing.
    pub fn create_context_set(&self) -> Result<Vec<ExecutionContext<'_>>, ClaspError> {
        let mut ctxs = Vec::with_capacity(self.engines.len());
        for eng in &self.engines {
            ctxs.push(eng.create_context()?);
        }
        Ok(ctxs)
    }
}

#[cfg(test)]
mod tests {
    use super::EngineBank;
    use clasp_rx::{build_mock_plan, EngineSchema, NeuralRxEngine, TensorDtype};
    use zeph_iq::{CudaStream, OfdmGridShape, SampleDtype, SlotPool};

    #[test]
    fn zero_drop_live_profile_hot_swap() {
        let shape = OfdmGridShape::nr_pusch_compact();
        let plan_a = build_mock_plan(shape, TensorDtype::F16);
        let plan_b = build_mock_plan(shape, TensorDtype::F16);
        let eng_a = NeuralRxEngine::from_plan_bytes(
            &plan_a,
            EngineSchema::for_pusch(shape, TensorDtype::F16),
        )
        .expect("eng_a");
        let eng_b = NeuralRxEngine::from_plan_bytes(
            &plan_b,
            EngineSchema::for_pusch(shape, TensorDtype::F16),
        )
        .expect("eng_b");

        let bank = EngineBank::new(vec![eng_a, eng_b]).expect("bank");
        let mut ctxs = bank.create_context_set().expect("contexts");
        let pool = SlotPool::new_with_dtype(shape, SampleDtype::F16, 4).expect("pool");
        let stream = CudaStream::new().expect("stream");

        let mut completed = 0usize;
        for tti in 0..200_u64 {
            if tti % 25 == 0 {
                let target = ((tti / 25) as usize) % bank.len();
                let _gen = bank.swap_active(target).expect("hot swap");
            }
            let slot = pool.try_acquire().expect("no drops during hot swap");
            let mut in_flight = slot.submit_h2d(&stream).expect("h2d");
            let active = bank.active_index();
            ctxs[active]
                .enqueue_slot(&mut in_flight, &stream)
                .expect("enqueue active profile");
            in_flight.enqueue_d2h(&stream).expect("d2h");
            let _done = in_flight.synchronize().expect("sync");
            completed += 1;
        }
        assert_eq!(completed, 200);
        assert_eq!(bank.generation(), 9); // 1 initial + 8 swaps
    }
}
